import sys, glob, os, numpy as np
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'S*R*.txt'))):
    a = np.loadtxt(f)
    lab = a[:, -1].astype(int)
    # freeze events = contiguous runs of label 2
    ev = int(((lab == 2) & (np.r_[0, lab[:-1]] != 2)).sum())
    rows.append((os.path.basename(f), a.shape[0], a.shape[1], int((lab == 0).sum()), int((lab == 1).sum()), int((lab == 2).sum()), ev, int(np.isnan(a).sum())))
print('file        rows  cols  label0  label1  label2(freeze)  events  NaN')
for r in rows: print('%-10s %6d %5d %7d %7d %9d %11d %7d' % r)
tot = np.array([r[1:] for r in rows]).sum(0)
print('TOTAL rows=%d  label0=%d label1=%d label2=%d  events=%d' % (tot[0], tot[2], tot[3], tot[4], tot[5]))
