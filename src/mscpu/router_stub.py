"""router_stub.py -- lgbmr-led ROUTER, dormant default-off (N15 stub).
Routes libmax<0.9 queries to lgbmr list when model file present;
else bit-identical fallback to entropy_router_order. No serving change
until falsifier passes (novel>=0.9, staged>=0.99, gates GREEN).
"""
def route(libmax, has_model, lgbmr_list, fallback_list, tau=0.9):
    if has_model and libmax < tau:
        return list(lgbmr_list)
    return list(fallback_list)
