"""Export the aggregate presentation tables used by the Aligned manuscript."""
from pathlib import Path
import pandas as pd
from repro_config import parser,configure
def finalize(folder):
    folder=Path(folder)
    assoc=pd.read_csv(folder/'etable2_gemma_site_comparison.csv')
    assoc=assoc[~assoc.SNP.isin(['rs34291820','rs2541610'])]
    assert len(assoc)==8
    assoc.to_csv(folder/'Table_S2_associations.csv',index=False,float_format='%.17g')
    models=pd.read_csv(folder/'etable10_model_benchmarks.csv')
    selected=models.iloc[[0,2,3,4,6,7,8,12,14,15,16]]
    assert len(selected)==11
    selected.to_csv(folder/'Table_S10_models.csv',index=False,float_format='%.17g')
    print('Final presentation: eight priority variants and eleven reported models/comparators.')
if __name__=='__main__':
    args=configure(parser(__doc__).parse_args());finalize(args.results_dir)
