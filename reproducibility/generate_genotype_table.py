"""Calculate the eight-variant genotype counts and unadjusted tests for eTable 4."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency,fisher_exact
from repro_config import parser,configure,require_files
VARIANTS=[
 ('rs921067336','BCL11A','T',['TA/TA','T/TA','T/T']),
 ('rs10209114','ETAA1','T',['C/C','T/C','T/T']),
 ('rs13109747','DCHS2','T',['C/C','T/C','T/T']),
 ('rs12500437','DCHS2','T',['G/G','T/G','T/T']),
 ('rs10017772','DCHS2','C',['T/T','C/T','C/C']),
 ('rs11754021','HBS1L','G',['A/A','G/A','G/G']),
 ('rs34198557','EML1','T',['C/C','C/T','T/T']),
 ('rs16966563','NOS2','C',['T/T','T/C','C/C']),
]
def generate(data_dir,results_dir):
    require_files(data_dir,['all.raw','toal.raw'])
    data=pd.concat([pd.read_csv(data_dir/n,sep=r'\s+') for n in ['all.raw','toal.raw']],ignore_index=True)
    rows=[]
    for rs,gene,allele,labels in VARIANTS:
        column=rs+'_'+allele
        if column not in data:raise ValueError('Missing or differently coded genotype '+column)
        a=data.loc[data.PHENOTYPE==1,column].dropna().to_numpy();b=data.loc[data.PHENOTYPE==2,column].dropna().to_numpy()
        counts=np.array([[(a==i).sum(),(b==i).sum()] for i in range(3)])
        used=counts[counts.sum(axis=1)>0]
        chi,p,df,_=chi2_contingency(used,correction=used.shape==(2,2))
        dominant=fisher_exact([[(a==0).sum(),(a>=1).sum()],[(b==0).sum(),(b>=1).sum()]]).pvalue
        for i,label in enumerate(labels):
            rows.append({'Variant':rs,'Gene':gene,'Genotype':label,'Non_Poor_Count':int(counts[i,0]),
                'Non_Poor_Percent':100*counts[i,0]/len(a),'Responder_Count':int(counts[i,1]),
                'Responder_Percent':100*counts[i,1]/len(b),'Chi_square':float(chi),'df':int(df),
                'Genotype_P':float(p),'Dominant_Fisher_P':float(dominant)})
    out=pd.DataFrame(rows);out.to_csv(results_dir/'etable4_genotype_counts_and_tests.csv',index=False,float_format='%.17g')
    return out
if __name__=='__main__':
    args=configure(parser(__doc__).parse_args());print('Generated',len(generate(args.data_dir,args.results_dir)),'genotype rows for eight variants.')
