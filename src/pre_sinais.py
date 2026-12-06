import sys, pickle, cota_cauda as C
bs=[float(x) for x in sys.argv[1].split(',')]
out={}
for bb in bs:
    for th in [0.5,0.75,1.0]:
        for obs in 'FS':
            ok,xs,w=C.sinais_e_w(th,obs,bb); out[(bb,th,obs)]=(ok,xs,[x.str(30,radius=True) for x in w]); print(bb,th,obs,ok,flush=True)
pickle.dump(out,open(sys.argv[2],'wb'))
