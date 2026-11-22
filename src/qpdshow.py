import sys
import numpy as np
import h5py
import matplotlib.pyplot as plt

# slanted sum on axis 0
def slsum(na, slope):
    n,m = na.shape
    la = np.zeros(m)
    for y in range(m):
        s = 0.0
        for x in range(n):
            ydash = y + int(slope*x)
            if y < 0:
                y = 0
            if y > m-1:
                y = m-1
            s += na[x, ydash]
        la[y] = s
    return la

#print(sys.argv)
if len(sys.argv) < 2:
    print('error: h5 file name required')
    exit()

h5file = None
imgfile = None
title_string = None
marking = False
accum = False
cmap = 'plasma'

alpha_start = 2300
alpha_step = 1
time_step = 0.01
qpd_start = 0.7
qpd_end = 1.2

for i in range(1,len(sys.argv)):
    argstr = sys.argv[i]
    if argstr.startswith('--title='):
        title_string = argstr[len('--title='):]
    elif argstr.startswith('--cmap='):
        cmap = argstr[len('--cmap='):]
    elif argstr.endswith('.h5'):
        if h5file == None:
            h5file = argstr
        else:
            print('??? extra .h5 file')
    elif argstr.endswith('.png'):
        if imgfile == None:
            imgfile = argstr
        else:
            print('??? extra .png file')
    elif argstr == '--acc':
        accum = True
    elif argstr == '--mark':
        marking = True
    elif argstr == '-h' or argstr == '--help':
        print('usage: python '+sys.argv[0] + ' qpd_data_file.h5 [image_file.png] [--title=title_string] [--cmap=cmap_name] [--mark]')
        exit()
    else:
        print('extra argument: ' + argstr)

if h5file == None:
    print('no h5 file')
    exit()

h5file = h5py.File(h5file, "r")
dset = h5file['/qpddataset']
darray = dset[:]
fadeout = int((qpd_end - qpd_start) / time_step)
darray = darray[:-fadeout,:]
tend = darray.shape[0] * time_step
na = darray.T / np.max(darray)
alpha_end = alpha_start + darray.shape[1]*alpha_step

if accum:
    #la0 = np.sum(na, axis=0)
    #y0 = la0 / np.max(la0)
    # If 2500 curve starts ~0.04 sec early to 2300 curve, two curves looks to be close at
    # the interval [0.7, 1.2].  (0.7+1.2)/2*((2500/2300)^0.5-1) = 0.04044...
    # -0.04 sec = -4 ticks and -4/(2500-2300) = -0.02
    # This slanted sum makes the peaks a little sharper.
    sl_ticks = (qpd_start+qpd_end)/2 * ((alpha_end/alpha_start)**0.5-1)
    sl = -(sl_ticks/time_step) / (alpha_end-alpha_start)
    #print(sl)
    la = slsum(na, sl)
    y = la / np.max(la)
    x = np.arange(0, tend, 0.01)
    plt.plot(x, y, label="slanted sum")
    #plt.plot(x,y0, label="simple sum")
    #plt.legend()
    plt.ylabel('mag')
else:
    im = plt.imshow(na, origin='lower', extent=[0, tend, alpha_start, alpha_end], aspect='auto', cmap=cmap)
    if marking:
        max_row, max_col = np.unravel_index(np.argmax(na), na.shape)
        max_x = (max_col / na.shape[1]) * tend
        max_y = max_row + alpha_start
        plt.scatter(max_x, max_y, color="white", marker="x", s=30, linewidths=1, label="")
        plt.colorbar(im)
        plt.ylabel('curve coeff')

plt.xlabel('time (sec)')
if title_string != None:
    plt.title(title_string)
if imgfile:
    plt.savefig(imgfile)
else:
    plt.show()
