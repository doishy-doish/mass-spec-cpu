#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <jansson.h>
#include <zstd.h>

// cpreload: slim store -> preload JSON lines (same wire format as Python build_preload_chunks_slim).
// Lossless in VALUE (bit-identical f64 after parse), not byte-identical JSON:
//  - floats emitted with %.17g (round-trip) vs Python repr (shortest round-trip); both parse to same binary64.
//  - NaN never emitted (ce/neutrals NaN -> null, like Python).
//  - key sort via strcmp == Python sorted() for ASCII inchikey14 (verified: keys are [A-Z0-9], pure ASCII).
//  - grouping preserves row order (iterate j=0..n-1, append), same as Python lib_by_key.
// Slim codec: CODEC f64bitdelta+zstd3+ce1. mz_data is int64 deltas of f64 bit patterns,
// cumsum in int64 (no wraparound per builder invariant), reinterpret bits as f64 (like nh.cumsum_i64_to_f64).

static void die(const char *msg){ fprintf(stderr, "cpreload FATAL: %s\n", msg); exit(1); }

static uint8_t *read_file(const char *path, size_t *out_len){
  FILE *f=fopen(path,"rb");
  if(!f){ fprintf(stderr,"open %s failed\n",path); exit(1); }
  fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
  if(n<0) die("ftell failed");
  uint8_t *b=malloc(n?n:1);
  if(n>0 && fread(b,1,n,f)!=(size_t)n) die("read failed");
  fclose(f);
  *out_len=(size_t)n;
  return b;
}

static void *zstd_decompress(const uint8_t *src,size_t slen,size_t *out_len){
  // try streaming with growing buffer (slim files up to ~1GB decompressed)
  size_t cap = slen*4+1024*1024;
  if(cap<1024*1024) cap=1024*1024;
  void *dst=malloc(cap);
  for(;;){
    size_t got=ZSTD_decompress(dst,cap,src,slen);
    if(!ZSTD_isError(got)){ *out_len=got; return dst; }
    // grow on dstSize_tooSmall, fail otherwise
    cap*=2;
    if(cap> (size_t)4*1024*1024*1024UL) die("zstd decompress too big");
    dst=realloc(dst,cap);
  }
}

// JSON string emit with same escaping as Python json.dumps (ASCII-safe)
static void json_emit_str(FILE *o, const char *s){
  fputc('"',o);
  for(const unsigned char *p=(const unsigned char*)s; *p; p++){
    unsigned char c=*p;
    if(c=='"') fputs("\"",o);
    else if(c=='\\') fputs("\\",o);
    else if(c=='\b') fputs("\b",o);
    else if(c=='\f') fputs("\f",o);
    else if(c=='\n') fputs("\n",o);
    else if(c=='\r') fputs("\r",o);
    else if(c=='\t') fputs("\t",o);
    else if(c<0x20){ fprintf(o,"\\u%04x",c); }
    else fputc(c,o);
  }
  fputc('"',o);
}

static void emit_f64_or_null(FILE *o, double v){
  if(isnan(v)) fputs("null",o);
  else fprintf(o,"%.17g",v);
}

static char *path_join(const char *dir,const char *name){
  size_t n=strlen(dir)+strlen(name)+2;
  char *p=malloc(n);
  snprintf(p,n,"%s/%s",dir,name);
  return p;
}

// globals for sort comparator
static const char **G_keys;
static int cmp_keypos(const void *a,const void *b){
  int ia=*(const int*)a, ib=*(const int*)b;
  return strcmp(G_keys[ia],G_keys[ib]);
}

int main(int argc,char **argv){
  if(argc<2){ fprintf(stderr,"usage: cpreload <slim_dir> [max_keys] [per_chunk]\n"); return 2; }
  const char *sdir=argv[1];
  long max_keys = argc>2?atol(argv[2]):-1;
  int per = argc>3?atoi(argv[3]):500;
  if(per<=0) per=500;

  // manifest (rows, keys, mz_values) via jansson
  char *mp=path_join(sdir,"manifest.json");
  json_error_t err;
  json_t *man=json_load_file(mp,0,&err);
  if(!man){ fprintf(stderr,"manifest parse: %s\n",err.text); return 1; }
  long nrows=json_integer_value(json_object_get(man,"rows"));
  long nkeys_manifest=json_integer_value(json_object_get(man,"keys"));
  long mz_values=json_integer_value(json_object_get(man,"mz_values"));
  const char *codec=json_string_value(json_object_get(man,"codec"));
  if(!codec||strcmp(codec,"f64bitdelta+zstd3+ce1")!=0){ fprintf(stderr,"codec mismatch: %s\n",codec?codec:"(null)"); return 1; }
  free(mp);

  // keys.json
  char *kp=path_join(sdir,"keys.json");
  json_t *jkeys=json_load_file(kp,0,&err);
  if(!jkeys||!json_is_array(jkeys)){ fprintf(stderr,"keys.json parse\n"); return 1; }
  size_t nkeys=json_array_size(jkeys);
  if((long)nkeys!=nkeys_manifest){ fprintf(stderr,"keys len %zu != manifest %ld\n",nkeys,nkeys_manifest); return 1; }
  const char **keys=malloc(nkeys*sizeof(char*));
  for(size_t i=0;i<nkeys;i++) keys[i]=json_string_value(json_array_get(jkeys,i));
  free(kp);

  // smiles.json (object key->smiles)
  char *sp=path_join(sdir,"smiles.json");
  json_t *jsmi=json_load_file(sp,0,&err);
  if(!jsmi||!json_is_object(jsmi)){ fprintf(stderr,"smiles.json parse\n"); return 1; }
  free(sp);

  // helper to load zstd buffer
  #define LOAD_ZSTD(name, outp, outn) do{ \
    char *pp=path_join(sdir,name); \
    size_t clen; uint8_t *cb=read_file(pp,&clen); \
    size_t dlen; void *db=zstd_decompress(cb,clen,&dlen); \
    free(cb); free(pp); outp=db; outn=dlen; \
  }while(0)

  void *b_key_idx; size_t n_key_idx;
  void *b_prec; size_t n_prec;
  void *b_mz_off; size_t n_mz_off;
  void *b_ce; size_t n_ce;
  void *b_neut; size_t n_neut;
  void *b_mz_data; size_t n_mz_data;
  void *b_int_data; size_t n_int_data;
  LOAD_ZSTD("key_idx.int32.zst", b_key_idx, n_key_idx);
  LOAD_ZSTD("prec.f64.zst", b_prec, n_prec);
  LOAD_ZSTD("mz_off.int64.zst", b_mz_off, n_mz_off);
  LOAD_ZSTD("ce.f64.zst", b_ce, n_ce);
  LOAD_ZSTD("neutrals.f64.zst", b_neut, n_neut);
  LOAD_ZSTD("mz_data.zst", b_mz_data, n_mz_data);
  LOAD_ZSTD("int_data.zst", b_int_data, n_int_data);

  if(n_key_idx!=(size_t)nrows*4){ fprintf(stderr,"key_idx len %zu != rows*4\n",n_key_idx); return 1; }
  if(n_prec!=(size_t)nrows*8){ fprintf(stderr,"prec len\n"); return 1; }
  if(n_mz_off!=(size_t)(nrows+1)*8){ fprintf(stderr,"mz_off len\n"); return 1; }
  if(n_ce!=(size_t)nrows*8){ fprintf(stderr,"ce len\n"); return 1; }
  if(n_neut!=nkeys*8){ fprintf(stderr,"neutrals len %zu != keys*8\n",n_neut); return 1; }

  int32_t *key_idx=(int32_t*)b_key_idx;
  double *prec=(double*)b_prec;
  int64_t *mz_off=(int64_t*)b_mz_off;
  double *ce=(double*)b_ce;
  double *neut=(double*)b_neut;

  // mz deltas -> cumsum (uint64 to avoid UB, no wraparound per invariant) -> reinterpret as f64
  if(n_mz_data%8!=0){ fprintf(stderr,"mz_data not multiple of 8\n"); return 1; }
  size_t n_mz_vals=n_mz_data/8;
  if((long)n_mz_vals!=mz_values){ fprintf(stderr,"mz_data vals %zu != manifest %ld\n",n_mz_vals,mz_values); return 1; }
  int64_t *deltas=(int64_t*)b_mz_data;
  double *mz_all=malloc(n_mz_vals*sizeof(double));
  uint64_t acc=0;
  for(size_t i=0;i<n_mz_vals;i++){ acc+=(uint64_t)deltas[i]; double v; memcpy(&v,&acc,8); mz_all[i]=v; }

  if(n_int_data%8!=0){ fprintf(stderr,"int_data not multiple of 8\n"); return 1; }
  size_t n_int_vals=n_int_data/8;
  double *int_all=(double*)b_int_data;
  (void)n_int_vals;

  // sort key positions by key string (ASCII => matches Python sorted)
  int *order=malloc(nkeys*sizeof(int));
  for(size_t i=0;i<nkeys;i++) order[i]=(int)i;
  G_keys=keys;
  qsort(order,nkeys,sizeof(int),cmp_keypos);
  long nout = (max_keys>=0 && max_keys<(long)nkeys)?max_keys:(long)nkeys;

  // group rows by key: count then fill (row order preserved)
  // key_pos per row -> key position index; need counts per key
  // Build row lists per key via counting sort style
  size_t *cnt=calloc(nkeys,sizeof(size_t));
  for(long j=0;j<nrows;j++){
    int32_t kp_=key_idx[j];
    if(kp_<0||(size_t)kp_>=nkeys){ fprintf(stderr,"key_idx out of range\n"); return 1; }
    cnt[kp_]++;
  }
  // start offsets per key
  size_t *start=malloc(nkeys*sizeof(size_t));
  size_t tot=0;
  for(size_t i=0;i<nkeys;i++){ start[i]=tot; tot+=cnt[i]; }
  int *rows_of_key=malloc(tot*sizeof(int));
  size_t *fill=malloc(nkeys*sizeof(size_t));
  memcpy(fill,start,nkeys*sizeof(size_t));
  // need per-key cursors: reuse cnt as filled? use separate next array
  size_t *nxt=malloc(nkeys*sizeof(size_t));
  memcpy(nxt,start,nkeys*sizeof(size_t));
  for(long j=0;j<nrows;j++){
    int32_t kp_=key_idx[j];
    rows_of_key[nxt[kp_]++]=(int)j;
  }
  free(fill); free(nxt);

  // emit chunks
  for(long c0=0;c0<nout;c0+=per){
    long c1=c0+per; if(c1>nout) c1=nout;
    fputs("{\"preload\":{\"keys\":[",stdout);
    for(long ci=c0;ci<c1;ci++){
      if(ci>c0) fputc(',',stdout);
      json_emit_str(stdout, keys[order[ci]]);
    }
    fputs("],\"smiles\":[",stdout);
    for(long ci=c0;ci<c1;ci++){
      if(ci>c0) fputc(',',stdout);
      int kpos=order[ci];
      json_t *v=json_object_get(jsmi, keys[kpos]);
      const char *s=v?json_string_value(v):"";
      json_emit_str(stdout, s?s:"");
    }
    fputs("],\"neutrals\":[",stdout);
    for(long ci=c0;ci<c1;ci++){
      if(ci>c0) fputc(',',stdout);
      emit_f64_or_null(stdout, neut[order[ci]]);
    }
    // placeholder replaced below (need kpos loop var fix)
    fputs("],\"specs\":[",stdout);
    for(long ci=c0;ci<c1;ci++){
      if(ci>c0) fputc(',',stdout);
      int kpos=order[ci];
      fputc('[',stdout);
      size_t s0=start[kpos], s1=s0+cnt[kpos];
      for(size_t ri=s0;ri<s1;ri++){
        if(ri>s0) fputc(',',stdout);
        int j=rows_of_key[ri];
        int64_t a=mz_off[j], b=mz_off[j+1];
        fputs("{\"mzs\":[",stdout);
        for(int64_t k=a;k<b;k++){
          if(k>a) fputc(',',stdout);
          fprintf(stdout,"%.17g",mz_all[k]);
        }
        fputs("],\"ints\":[",stdout);
        for(int64_t k=a;k<b;k++){
          if(k>a) fputc(',',stdout);
          fprintf(stdout,"%.17g",int_all[k]);
        }
        fputs("],\"prec\":",stdout);
        fprintf(stdout,"%.17g",prec[j]);
        fputs(",\"ce\":",stdout);
        emit_f64_or_null(stdout, ce[j]);
        fputc('}',stdout);
      }
      fputc(']',stdout);
    }
    fputs("]}}",stdout);
    fputc('\n',stdout);
  }
  return 0;
}
