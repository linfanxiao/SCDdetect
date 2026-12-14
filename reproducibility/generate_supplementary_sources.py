"""Generate aggregate source CSV/TSV files for supplementary tables 1, 3 and 7.

Annotation decisions are supplied as curated allele/transcript records. Original
VEP responses remain alongside them; this script does not query an annotation API.
"""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from regenerate_statistics import TRAIT_LOCI,bh_adjust
from repro_config import parser,configure,require_files

HERE=Path(__file__).resolve().parent
TRAITS={'Hb':'Hb','MCV':'VGM','MCH':'HGM','WBC':'WBC','Reticulocytes':'RETIC'}
HU_NAMES={'rs':'Variant','chr':'Chromosome','ps':'Position (GRCh37)','allele1':'Effect allele',
    'allele0':'Other allele','af':'Effect allele frequency','n_miss':'Missing genotypes, n',
    'beta':'Effect estimate','se':'Standard error','p_lrt':'Likelihood ratio P value',
    'p_wald':'Wald P value','p_score':'Score-test P value'}

def generate(data_dir,source_dir,results_dir):
    require_files(source_dir,['phenotype_sample_sizes.json','curated_variant_annotations.tsv',
                             'curated_transcript_annotations.tsv','inter_anno_full.tsv'])
    for site,file in [('Luanda','luanda_pc15.assoc.txt'),('Bengo','bengo_pc0.assoc.txt')]:
        location=data_dir/file if (data_dir/file).exists() else source_dir/file
        data=pd.read_csv(location,sep='\t')
        frame=data[list(HU_NAMES)].rename(columns=HU_NAMES)
        frame['BH q value']=bh_adjust(data.p_lrt)
        columns=list(HU_NAMES.values());columns.insert(columns.index('Wald P value'),'BH q value')
        frame[columns].to_csv(results_dir/f'etable1_{site.lower()}_full_associations.csv',index=False,float_format='%.17g')
    sizes=json.loads((source_dir/'phenotype_sample_sizes.json').read_text())
    rows=[]
    for trait,slug in TRAITS.items():
        frames=[]
        for site in ['Luanda','Bengo']:
            path=source_dir/f'{site}_{slug}_posHU.assoc.txt';require_files(source_dir,[path.name])
            frame=pd.read_csv(path,sep='\t');frame['q']=bh_adjust(frame.p_lrt);frames.append(frame.set_index('rs'))
        lu,be=frames
        hits=sorted(set(lu.index[lu.p_lrt<.01])&set(be.index[be.p_lrt<.01]))
        for rs in hits:
            a,b=lu.loc[rs],be.loc[rs]
            if (a.allele1,a.allele0)==(b.allele1,b.allele0):reverse=False
            elif (a.allele1,a.allele0)==(b.allele0,b.allele1):reverse=True
            else:raise ValueError('Incompatible alleles for '+rs)
            beta=b.beta*(-1 if reverse else 1)
            rows.append({'Hematologic change':trait,'Variant':rs,'Chromosome':str(a.chr),'Position (GRCh37)':int(a.ps),
                'Effect allele':a.allele1,'Other allele':a.allele0,'Luanda phenotype n':sizes['Luanda'][trait],
                'Bengo phenotype n':sizes['Bengo'][trait],'Luanda effect estimate':a.beta,'Luanda standard error':a.se,
                'Luanda P value':a.p_lrt,'Luanda q value':a.q,'Bengo effect estimate':beta,'Bengo standard error':b.se,
                'Bengo P value':b.p_lrt,'Bengo q value':b.q,
                'Effect direction across sites':'Concordant' if np.sign(a.beta)==np.sign(beta) else 'Discordant',
                'Bengo allele coding reversed':'Yes' if reverse else 'No'})
    table=pd.DataFrame(rows)
    expected={(rs,t.strip()) for rs,v in TRAIT_LOCI for t in v.split(';')}
    if set(zip(table.Variant,table['Hematologic change']))!=expected:
        raise ValueError('The trait-selection source and TRAIT_LOCI disagree')
    table.to_csv(results_dir/'etable7_variant_trait_associations.csv',index=False,float_format='%.17g')
    for source,name in [('curated_variant_annotations.tsv','etable3_variant_annotations.tsv'),
                        ('curated_transcript_annotations.tsv','etable3_transcript_annotations.tsv'),
                        ('inter_anno_full.tsv','etable3_original_VEP_export.tsv')]:
        shutil.copy2(source_dir/source,results_dir/name)
    return table

def main():
    p=parser(__doc__);p.add_argument('--source-dir',type=Path,default=HERE/'table_source_data')
    args=configure(p.parse_args())
    table=generate(args.data_dir,args.source_dir.resolve(),args.results_dir)
    print(f'Generated eTables 1/3/7 aggregate sources: {len(table)} trait pairs, {(table["Effect direction across sites"]=="Concordant").sum()} concordant.')

if __name__=='__main__':main()
