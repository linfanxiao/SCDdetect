"""Draw supplementary ROC curves from aggregate rank counts of the recorded refit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

DATA = Path(__file__).resolve().parent/'plot_data'/'published_supplementary_roc.csv'
STYLES=[('Ridge','#3B7EA1'),('LASSO','#D66A5A'),
        ('Support vector machine','#8665A3'),('Random forest','#D9A74A')]


def rank_metrics(frame):
    fp=frame.False_positive_count.to_numpy(int);tp=frame.True_positive_count.to_numpy(int)
    n=int(frame.N_negative.iloc[0]);m=int(frame.N_positive.iloc[0])
    if fp[0]!=0 or tp[0]!=0 or fp[-1]!=n or tp[-1]!=m or np.any(np.diff(fp)<0) or np.any(np.diff(tp)<0):
        raise ValueError('Invalid ROC rank counts')
    v10=[];v01=[]
    for i in range(1,len(fp)):
        dn=fp[i]-fp[i-1];dp=tp[i]-tp[i-1]
        v10.extend([(n-fp[i]+dn/2)/n]*dp)
        v01.extend([(tp[i-1]+dp/2)/m]*dn)
    auc=float(np.mean(v10));var=np.var(v10,ddof=1)/m+np.var(v01,ddof=1)/n
    se=np.sqrt(var);z=1.96
    return fp/n,tp/m,auc,max(0,auc-z*se),min(1,auc+z*se)


def draw(ax, frame):
    for model,color in STYLES:
        sub=frame.loc[frame.Model==model].sort_values('Point')
        fpr,tpr,auc,lo,hi=rank_metrics(sub)
        ax.plot(fpr,tpr,lw=1.45,color=color,ls='--' if model=='Support vector machine' else '-',label=f'{model}: {auc:.3f} ({lo:.2f}–{hi:.2f})')
    ax.plot([0,1],[0,1],color='#94A3B8',lw=.75,ls='--')
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='False positive rate (1 − specificity)',
           ylabel='True positive rate (sensitivity)')
    ax.grid(color='#E2E8F0',lw=.45,ls='--');ax.legend(loc='lower right',fontsize=5.8)
    ax.set_xlabel('False positive rate (1 − specificity)',fontsize=7)
    ax.set_ylabel('True positive rate (sensitivity)',fontsize=7)
    ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6));ax.tick_params(labelsize=6.2)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)


def generate(plt, save):
    frame=pd.read_csv(DATA)
    fig,axes=plt.subplots(1,2,figsize=(7.08,3.25))
    for ax,key,title,letter in zip(axes,['5_variant_direct','7_variant_integrated'],
                                  ['5-variant direct panel','7-variant integrated panel'],['A','B']):
        draw(ax,frame.loc[frame.Feature_Set==key]);ax.set_title(title,fontsize=7.6)
        ax.text(-.18,1.03,letter,transform=ax.transAxes,fontsize=10)
    save(fig,'eFigure8_Genetic_Models_ROC')
    fig,ax=plt.subplots(figsize=(3.75,3.35));draw(ax,frame.loc[frame.Feature_Set=='Delta_5_clinical'])
    save(fig,'eFigure9_Clinical_Models_ROC')
