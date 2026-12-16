"""Training-only slewed-arm cohorts, distributed across clean/noisy rows."""
def moving_rows(ids,fraction):
    # Reserve modulo20 rows0..2 for the existing held FullLift stress cohort.
    slots=round(20*fraction)
    return (ids%20>=3)&(ids%20<3+slots)
