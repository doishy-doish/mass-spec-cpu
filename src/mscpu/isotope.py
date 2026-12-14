"""isotope.py -- M+1/M+2 envelope veto (N10). Pure stdlib.
Predict M+1 intensity from formula (C*0.01108 + N*0.00366 + S*0.0076 + ...);
veto candidates whose predicted envelope contradicts observed precursor
isotope peaks beyond tol. Never demotes without observed evidence.
"""
_M1 = {"C": 0.01108, "N": 0.00366, "S": 0.0076, "O": 0.00038, "H": 0.00015}

def predict_m1(counts):
    return sum(counts.get(el, 0) * v for el, v in _M1.items())

def veto(predicted, observed, tol=0.05):
    if observed is None:
        return False
    return abs(predicted - observed) > tol
