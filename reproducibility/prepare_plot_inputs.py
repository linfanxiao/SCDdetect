"""Derive plot inputs from the base matrices rather than relying on an old project tree."""
import ast
import pandas as pd
import numpy as np
from scipy.special import expit
from scipy.stats import mannwhitneyu
from run_unified_master_analysis import prep_scale, fit_l2_logistic, delong_ci
from repro_config import parser, configure, require_files


def prepare(data_dir, results_dir):
    require_files(data_dir, ['clean_preHU_18traits.csv', 'clean_delta_18traits.csv',
                            'all.raw','toal.raw','luanda_pc15.assoc.txt'])
    pre = pd.read_csv(data_dir / 'clean_preHU_18traits.csv').set_index('IID')
    delta = pd.read_csv(data_dir / 'clean_delta_18traits.csv').set_index('IID')
    if pre.index.has_duplicates or delta.index.has_duplicates or set(pre.index)!=set(delta.index):
        raise ValueError('Clinical participant identifiers do not match')
    post = pre.copy()
    for c in pre:
        if c not in ['Responder','Cohort']:
            post[c] = pre[c] + delta.loc[pre.index,c]
    post.reset_index().to_csv(results_dir/'clean_posHU_18traits.csv',index=False,float_format='%.17g')
    geno = pd.concat([pd.read_csv(data_dir/n,sep=r'\s+') for n in ['all.raw','toal.raw']],ignore_index=True)
    loci=['rs921067336','rs10209114','rs13109747','rs12500437','rs10017772',
          'rs11754021','rs34198557','rs16966563']
    rows=[]
    for rs in loci:
        col=next(c for c in geno if c.startswith(rs+'_'))
        non=geno.loc[geno.PHENOTYPE==1,col].value_counts().to_dict()
        resp=geno.loc[geno.PHENOTYPE==2,col].value_counts().to_dict()
        rows.append({'SNP':rs,'NonResp_0_1_2':repr({int(k):int(v) for k,v in non.items()}),
                     'Resp_0_1_2':repr({int(k):int(v) for k,v in resp.items()})})
    pd.DataFrame(rows).to_csv(results_dir/'fixed_chi_square_8snps.csv',index=False)
    # The five-fold PRS analysis follows the clinical matrix's participant order.
    # This is separate from the ten-repeat analysis in the primary model script.
    ordered=geno.set_index('IID').loc[delta.index].reset_index()
    y=(ordered.PHENOTYPE==2).astype(int).to_numpy()
    scores=pd.DataFrame({'IID':ordered.IID,'Responder':y})
    rng=np.random.default_rng(42)
    ip=np.where(y==1)[0];rng.shuffle(ip)
    ine=np.where(y==0)[0];rng.shuffle(ine)
    pp=np.array_split(ip,5);nn=np.array_split(ine,5)
    folds=[np.r_[pp[k],nn[k]] for k in range(5)]
    membership=np.zeros(len(y),dtype=int)
    for k,te in enumerate(folds):membership[te]=k+1
    scores['Fold']=membership
    summaries=[]
    cols5=['rs921067336_T','rs10209114_T','rs13109747_T','rs10017772_C','rs11754021_G']
    for count,cols,label in [(5,cols5,'5_SNP_Direct_Dedup'),
                              (7,cols5+['rs34198557_T','rs16966563_C'],'7_SNP_Panel_Dedup')]:
        X=ordered[cols].to_numpy(float);oof=np.zeros(len(y))
        for te in folds:
            tr=np.setdiff1d(np.arange(len(y)),te)
            a,b=prep_scale(X[tr],X[te]);w=fit_l2_logistic(a,y[tr],lam=2)
            oof[te]=b@w[1:]
        scores['OOF_PRS_'+label]=oof
        lu=ordered.IID.isin(geno.iloc[:98].IID).to_numpy()
        a,b=prep_scale(X[lu],X[~lu]);w=fit_l2_logistic(a,y[lu],lam=2)
        for evaluation,yy,ss in [('Luanda',y[lu],a@w[1:]),('Bengo',y[~lu],b@w[1:]),('All patients',y,oof)]:
            cal=fit_l2_logistic(ss[:,None],yy,lam=0)
            prob=expit(cal[0]+ss*cal[1]);null=yy.mean()
            ll=np.sum(yy*np.log(prob)+(1-yy)*np.log1p(-prob))
            ln=np.sum(yy*np.log(null)+(1-yy)*np.log1p(-null))
            r2=(1-np.exp(2*(ln-ll)/len(yy)))/(1-np.exp(2*ln/len(yy)))
            auc,lo,hi=delong_ci(yy,ss)
            nq=np.quantile(ss[yy==0],[.25,.5,.75]);rq=np.quantile(ss[yy==1],[.25,.5,.75])
            summaries.append({'Panel':count,'Cohort':evaluation,'N':len(yy),'Nagelkerke_R2':r2,
                              'AUC':auc,'CI_low':lo,'CI_high':hi,
                              'NonPoor_Q1':nq[0],'NonPoor_Median':nq[1],'NonPoor_Q3':nq[2],
                              'Responder_Q1':rq[0],'Responder_Median':rq[1],'Responder_Q3':rq[2],
                              'P':mannwhitneyu(ss[yy==0],ss[yy==1]).pvalue})
    scores.to_csv(results_dir/'clean_oof_prs_scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(summaries).to_csv(results_dir/'prs_summary_full_precision.csv',index=False,float_format='%.17g')
    print('Derived post-treatment clinical values and genotype counts from base inputs.')
    print('Rebuilt five-fold PRS scores, fold membership and all six cohort summaries.')


if __name__ == '__main__':
    a=configure(parser(__doc__).parse_args());prepare(a.data_dir,a.results_dir)
