S=11.5  # cell size (pt)
ET={1:'E1',2:'E2',3:'E3',4:'E4',5:'E5',6:'E6'}
GC={1:'GP',2:'GP',3:'GP',4:'GP',5:'GP',6:'GR',7:'GR',8:'GW',9:'GW',10:'GW',11:'GQ'}
LBL=['C_{1}','C_{2}','C_{3}','C_{4}','C_{5}','C_{6}','C_{7}','C_{8}','C_{9}','C_{10}','C_{q}']
CLB=['1','2','3','4','5','6','7','8','9','10','$q$']
TQ={(4,1):1,(6,2):1,(8,4):1,(9,5):1}
TH={(5,2):2,(9,6):2,(10,7):2,(7,1):3,(7,2):3,(7,11):3}
DR={(2,6):4,(3,5):4,(4,8):5,(5,1):6,(7,2):6,(9,4):6,(10,5):6}
REM=[6,7,8,9,11]
TOP=-46
out=[]
def P(s): out.append(s)
def grid(x0,types,title,rem=False):
    w=11*S
    P(rf'\node[anchor=base,font=\fontsize{{9}}{{10}}\selectfont] at ({x0+w/2:.2f}pt,{TOP+7:.2f}pt) {{{title}}};')
    for i in range(11):
        y=TOP-(i+1)*S
        P(rf'\node[anchor=east,text={GC[i+1]},inner sep=0pt,font=\fontsize{{9}}{{10}}\selectfont] at ({x0-2.5:.2f}pt,{y+S/2:.2f}pt) {{${LBL[i]}$}};')
        P(rf'\fill[{GC[i+1]}] ({x0-1.6:.2f}pt,{y+0.4:.2f}pt) rectangle ({x0-0.6:.2f}pt,{y+S-0.4:.2f}pt);')
        for j in range(11):
            t=types.get((i+1,j+1))
            fc=ET[t] if t else 'EMPTY'
            P(rf'\fill[{fc}] ({x0+j*S+0.4:.2f}pt,{y+0.4:.2f}pt) rectangle ({x0+(j+1)*S-0.4:.2f}pt,{y+S-0.4:.2f}pt);')
        if rem:
            xr=x0+w+4
            P(rf'\fill[{"REM" if (i+1) in REM else "EMPTY"}] ({xr+0.4:.2f}pt,{y+0.4:.2f}pt) rectangle ({xr+S-0.4:.2f}pt,{y+S-0.4:.2f}pt);')
    yb=TOP-11*S
    for j in range(11):
        P(rf'\fill[{GC[j+1]}] ({x0+j*S+0.4:.2f}pt,{yb-1.6:.2f}pt) rectangle ({x0+(j+1)*S-0.4:.2f}pt,{yb-0.6:.2f}pt);')
        P(rf'\node[anchor=north,text={GC[j+1]},inner sep=0pt,font=\fontsize{{8}}{{9}}\selectfont] at ({x0+j*S+S/2:.2f}pt,{yb-3:.2f}pt) {{{CLB[j]}}};')
    if rem:
        P(rf'\node[anchor=north,text=REM,inner sep=0pt,font=\fontsize{{9}}{{9}}\selectfont] at ({x0+w+4+S/2:.2f}pt,{yb-3:.2f}pt) {{$\bm{{e}}_{{\!f}}$}};')
X=[26,186,346]
grid(X[0],TQ,r'Torque \ $\bm{M}_{\tau_i}(\bm{J})$')
grid(X[1],TH,r'Thrust \ $\bm{M}_{T}(m)$')
grid(X[2],DR,r'Drift \ $\bm{L}_{f}(\bm{J},g)$ \ and remainder \ $\bm{e}_{\!f}$',rem=True)
open('grids.tex','w').write('\n'.join(out))
