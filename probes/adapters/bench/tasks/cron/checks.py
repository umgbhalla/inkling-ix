from datetime import datetime as D
from cron import next_run as n
def bad(s):
    try: n(s,D(2025,1,1))
    except ValueError: return True
    return False
C=[lambda:n("* * * * *",D(2025,1,1,0,0,30))==D(2025,1,1,0,1),lambda:n("0 0 1 1 *",D(2025,1,1))==D(2026,1,1),lambda:n("*/15 9-17 * * 1-5",D(2025,1,3,17,45))==D(2025,1,6,9,0),
lambda:n("0 0 29 2 *",D(2025,1,1))==D(2028,2,29),lambda:n("0 12 13 * 5",D(2025,1,1))==D(2025,1,3,12),lambda:n("0 12 * * 7",D(2025,1,1))==D(2025,1,5,12),lambda:n("0 12 * * 5-7",D(2025,1,4,13))==D(2025,1,5,12),
lambda:n("5,10-20/5 3 * * *",D(2025,1,1,3,10))==D(2025,1,1,3,15),lambda:n("0 0 */10 * 1",D(2025,1,1))==D(2025,3,31),lambda:n("59 23 31 12 *",D(2025,12,31,23,59))==D(2026,12,31,23,59),
lambda:bad("* * * *"),lambda:bad("60 * * * *"),lambda:bad("* * 0 * *"),lambda:bad("5-1 * * * *"),lambda:bad("*/0 * * * *"),lambda:bad("a * * * *"),lambda:bad("0 0 30 2 *"),lambda:bad("1,,2 * * * *"),lambda:bad("* * * * 8")]