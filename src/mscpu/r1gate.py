"""r1gate.py -- polarity-split Rank-1 protection gates (N8).
Separate Pos/Neg swap thresholds, fit on IK14-disjoint CV.
Swap rank1 only if challenger margin >= tau_mode and agreement votes >= need.
"""
def should_swap(margin, agree, tau_pos=0.08, tau_neg=0.12, need=3, polarity="pos"):
    tau = tau_pos if polarity == "pos" else tau_neg
    return bool(margin >= tau and agree >= need)
