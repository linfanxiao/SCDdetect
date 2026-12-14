"""Shared ROC and PRS plotting routines. Final Illustrator layouts are kept separately."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from run_unified_master_analysis import delong_ci, fit_l2_logistic, prep_scale

BLUE='#3B7EA1'; GOLD='#D9A74A'; INK='#334155'; GRID='#E2E8F0'


def roc_points(y, score):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    if not np.isfinite(score).all() or not set(np.unique(y)).issubset({0,1}):
        raise ValueError('ROC input contains invalid scores or outcome labels')
    order=np.argsort(-score,kind='stable');ss=score[order];yy=y[order]
    ends=np.r_[np.where(np.diff(ss)!=0)[0],len(ss)-1]
    tp=np.cumsum(yy)[ends];fp=1+ends-tp
    return np.r_[0,fp/(y==0).sum()],np.r_[0,tp/(y==1).sum()]


def panel_scores(data_dir, count):
    lu=pd.read_csv(data_dir/'all.raw',sep=r'\s+')
    be=pd.read_csv(data_dir/'toal.raw',sep=r'\s+')
    cols=['rs921067336_T','rs10209114_T','rs13109747_T','rs10017772_C','rs11754021_G']
    if count==7:cols+=['rs34198557_T','rs16966563_C']
    a,b=prep_scale(lu[cols].to_numpy(float),be[cols].to_numpy(float))
    y=(lu.PHENOTYPE==2).astype(int).to_numpy()
    w=fit_l2_logistic(a,y,lam=2.)
    return (y,a@w[1:]),((be.PHENOTYPE==2).astype(int).to_numpy(),b@w[1:])


def pooled_scores(path,count):
    if not path.is_file():
        raise FileNotFoundError('Original five-fold PRS score input is required for this panel: '+str(path)
                                +'. Repeated-CV predictions are a different analysis and are not substituted.')
    d=pd.read_csv(path)
    col=f'OOF_PRS_{"5_SNP_Direct_Dedup" if count==5 else "7_SNP_Panel_Dedup"}'
    missing={'Responder',col}-set(d)
    if missing:raise ValueError('PRS score file lacks columns: '+', '.join(sorted(missing)))
    return d.Responder.to_numpy(int),d[col].to_numpy(float)


def plot_prs_roc(ax,data_dir,score_path,count):
    lu,be=panel_scores(data_dir,count);pooled=pooled_scores(score_path,count)
    for (y,s),label,color,ls in [(lu,'Luanda (n = 98)',BLUE,'--'),
                                  (be,'Bengo (n = 27)',GOLD,'-'),
                                  (pooled,'All patients (n = 125)','#8665A3','-')]:
        fpr,tpr=roc_points(y,s);auc,lo,hi=delong_ci(y,s)
        ax.plot(fpr,tpr,color=color,ls=ls,lw=1.4,label=f'{label}: {auc:.3f} ({lo:.2f}–{hi:.2f})')
    ax.plot([0,1],[0,1],ls=':',color='#94A3B8',lw=.8)
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='False positive rate (1 − specificity)',
           ylabel='True positive rate (sensitivity)')
    ax.grid(color=GRID,lw=.45,ls='--');ax.legend(loc='lower right',fontsize=5.8)
    ax.set_xlabel('False positive rate (1 − specificity)',fontsize=7)
    ax.set_ylabel('True positive rate (sensitivity)',fontsize=7)
    ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6));ax.tick_params(labelsize=6.2)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)


def plot_prs_boxes(axes,data_dir,score_path,count):
    be=panel_scores(data_dir,count)[1];pooled=pooled_scores(score_path,count)
    rng=np.random.default_rng(42)
    lo=min(float(min(be[1])),float(min(pooled[1])));hi=max(float(max(be[1])),float(max(pooled[1])))
    span=max(hi-lo,1e-6);bar=hi+.09*span
    for i,(ax,(y,s),label) in enumerate(zip(axes,[be,pooled],['Bengo (n = 27)','All patients (n = 125)'])):
        a=s[y==0];b=s[y==1]
        bp=ax.boxplot([a,b],positions=[0,1],widths=.44,patch_artist=True,showfliers=False,
                      boxprops={'linewidth':.7,'edgecolor':INK},medianprops={'linewidth':1,'color':INK},
                      whiskerprops={'linewidth':.7,'color':INK},capprops={'linewidth':.7,'color':INK})
        for box,c in zip(bp['boxes'],['#EFE0BE','#B8D0DD']):box.set_facecolor(c)
        for k,v,c in [(0,a,GOLD),(1,b,BLUE)]:
            ax.scatter(k+rng.uniform(-.14,.14,len(v)),v,s=11,color=c,alpha=.8,edgecolors='white',linewidths=.25,zorder=3)
        ax.plot([0,0,1,1],[bar-.04*span,bar,bar,bar-.04*span],lw=.7,color=INK)
        p=mannwhitneyu(a,b,alternative='two-sided').pvalue
        ax.text(.5,bar+.025*span,'P < 0.001' if p<.001 else f'P = {p:.3f}',ha='center',fontsize=6.2)
        ax.set(xlim=(-.52,1.52),ylim=(lo-.1*span,bar+.2*span),xticks=[0,1],
               xticklabels=['Non-/Poor','Resp.'],xlabel=label)
        ax.set_xlabel(label,fontsize=6.2);ax.tick_params(labelsize=6.2)
        if i==0:ax.set_ylabel(f'{count}-variant PRS',fontsize=7)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.axhline(0,color='#94A3B8',ls='--',lw=.7);ax.grid(axis='y',color=GRID,lw=.45)


def make_prs_figure(plt,data_dir,score_path,count,save):
    fig=plt.figure(figsize=(7.08,3.0));gs=fig.add_gridspec(1,3,width_ratios=[1.7,1,1],wspace=.4)
    a=fig.add_subplot(gs[0,0]);axes=[fig.add_subplot(gs[0,1]),fig.add_subplot(gs[0,2])]
    plot_prs_roc(a,data_dir,score_path,count);plot_prs_boxes(axes,data_dir,score_path,count)
    a.text(-.18,1.03,'A',transform=a.transAxes,fontsize=10)
    axes[0].text(-.35,1.03,'B',transform=axes[0].transAxes,fontsize=10)
    save(fig,f'eFigure{3 if count==5 else 7}_{count}Variant_PRS')
