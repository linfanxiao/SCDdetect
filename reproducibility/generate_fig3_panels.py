"""Export Figure 3 in its approved source layout, with corrected variant-trait links.

Original SVG templates own typography, marker sizes and geometry. Clinical
statistics are recalculated before export. Different clinical inputs are rejected
so that the original scatter/heatmap geometry cannot silently represent new data.
Final native Illustrator composition is delivered separately.
"""
from pathlib import Path
import hashlib,json,re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from regenerate_statistics import TRAIT_LOCI,bh_adjust
from repro_config import parser,configure,require_files

TEMPLATES=Path(__file__).resolve().parent/'plot_templates'
NS={'s':'http://www.w3.org/2000/svg'}
ET.register_namespace('','http://www.w3.org/2000/svg')
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
COLORS={'Hb':'#d66a5a','MCV':'#d9a74a','MCH':'#3b7ea1','WBC':'#8665a3','Reticulocytes':'#7c8ea6'}
OLD_COLORS={**COLORS,'WBC':'#4ca894'}
TRAITS=['HbF','Pain crises','Transfusions','Hospitalizations','Hb','RBC','MCV','MCH','WBC',
        'NEUT','PLT','RETIC','CREAT','LDH','Total urea','BILT','AST','ALT']

def pairs():
    return [(rs,t.strip()) for rs,labels in TRAIT_LOCI for t in labels.split(';')]

def nums(path):
    return np.array([float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',path)]).reshape(-1,2)

def original_style(root):
    for node in root.iter():
        style=node.get('style')
        if style:
            # Match the assembled artwork's purple WBC/density key and Arial.
            style=style.replace('#4ca894','#8665a3').replace('#2e7d6b','#62467e')
            node.set('style',re.sub(r"font-family: [^;]+",'font-family: Arial, sans-serif',style))
    return root

def network_svg():
    root=ET.parse(TEMPLATES/'Fig3A_Clinical_Heatmap_Network.svg').getroot()
    curves=[p for p in root.findall('.//s:path',NS) if ' Q ' in p.get('d','') and 'stroke:' in p.get('style','')]
    assert len(curves)==23
    ends=np.unique(np.round(np.array([nums(p.get('d'))[-1] for p in curves]),6),axis=0)
    texts={''.join(t.itertext()).strip():t for t in root.findall('.//s:text',NS) if ''.join(t.itertext()).strip().startswith('rs')}
    nodes={}
    for rs,t in texts.items():
        xy=np.array([float(t.get('x')),float(t.get('y'))])
        end=min(ends,key=lambda e:np.linalg.norm(e-xy))
        assert np.linalg.norm(xy-end)<4.1
        nodes[rs]=end
    assert len(nodes)==21
    anchors={trait:nums(next(p.get('d') for p in curves if f'stroke: {color}' in p.get('style')))[0]
             for trait,color in OLD_COLORS.items()}
    newnodes=dict(nodes)
    for rs,slot in [('rs168562','rs57723665'),('rs56216150','rs168562'),('rs1883354','rs56216150'),
                    ('rs142959370','rs1883354'),('rs1564897830','rs142959370'),('rs57723665','rs1564897830')]:
        newnodes[rs]=nodes[slot]
    key_styles={rs:next(p.get('style') for p in curves if np.linalg.norm(nums(p.get('d'))[-1]-nodes[rs])<.01)
                for rs in ['rs34198557','rs16966563']}
    for path,(rs,trait) in zip(curves,pairs()):
        start,end=anchors[trait],newnodes[rs];dx,dy=end-start
        ctrl=(start+end)/2+np.array([.08*dy,-.14*dx])
        path.set('d',f'M {start[0]:.6f} {start[1]:.6f} Q {ctrl[0]:.6f} {ctrl[1]:.6f} {end[0]:.6f} {end[1]:.6f}')
        path.set('style',key_styles[rs] if rs in key_styles else
                 f'fill: none; opacity: 0.72; stroke: {COLORS[trait]}; stroke-width: 0.72; stroke-linejoin: miter; stroke-linecap: round')
    marker_by_rs={}
    for rs,oldpoint in nodes.items():
        found=[u for u in root.findall('.//s:use',NS) if u.get('x') and u.get('y') and
               np.linalg.norm(np.array([float(u.get('x')),float(u.get('y'))])-oldpoint)<.005]
        assert len(found)==1,(rs,len(found))
        marker_by_rs[rs]=found[0]
    for rs,newpoint in newnodes.items():
        oldpoint=nodes[rs];shift=newpoint-oldpoint;t=texts[rs]
        x=float(t.get('x'))+shift[0];y=float(t.get('y'))+shift[1]
        t.set('x',f'{x:.6f}');t.set('y',f'{y:.6f}');t.set('transform',f'rotate(-0 {x:.6f} {y:.6f})')
        u=marker_by_rs[rs];u.set('x',f'{newpoint[0]:.6f}');u.set('y',f'{newpoint[1]:.6f}')
        traits=dict(TRAIT_LOCI)[rs].split(';')
        if len(traits)==1 and rs not in key_styles:
            u.set('style',re.sub(r'fill: #[0-9a-f]+',f'fill: {COLORS[traits[0]]}',u.get('style')))
    return original_style(root)

def circos_svg():
    root=ET.parse(TEMPLATES/'Fig3B_Circos_360_Concentric.svg').getroot()
    uses=[root.find(f'.//s:g[@id="PathCollection_{i}"]//s:use',NS) for i in range(1,24)]
    xy=[np.array([float(u.get('x')),float(u.get('y'))]) for u in uses]
    a,b,c,d=xy[5],xy[6],xy[7],xy[8]
    t=np.linalg.solve(np.column_stack([b-a,-(d-c)]),c-a)[0];center=a+t*(b-a)
    radii={trait:np.linalg.norm(xy[i]-center) for trait,i in [('Hb',0),('MCV',4),('MCH',6),('WBC',11),('Reticulocytes',16)]}
    original_rs=['rs59962676','rs1320571','rs56251726','rs11371','rs57723665','rs168562','rs168562',
                 'rs56216150','rs56216150','rs1883354','rs142959370','rs35182373','rs9494166','rs4617548',
                 'rs34198557','rs16966563','rs61738760','rs1564897830','rs10189857','rs6545817','rs6569990','rs2515641','rs1137933']
    units={rs:(point-center)/np.linalg.norm(point-center) for rs,point in zip(original_rs,xy)}
    styles={trait:uses[i].get('style') for trait,i in [('Hb',0),('MCV',4),('MCH',6),('WBC',11),('Reticulocytes',16)]}
    href='{http://www.w3.org/1999/xlink}href'
    marker_ids={trait:uses[i].get(href) for trait,i in [('Hb',0),('MCV',4),('MCH',6),('WBC',11),('Reticulocytes',16)]}
    key_styles={original_rs[i]:uses[i].get('style') for i in [14,15]}
    key_ids={original_rs[i]:uses[i].get(href) for i in [14,15]}
    assert len(pairs())==len(uses)
    for u,(rs,trait) in zip(uses,pairs()):
        point=center+units[rs]*radii[trait]
        u.set('x',f'{point[0]:.6f}');u.set('y',f'{point[1]:.6f}')
        u.set('style',key_styles.get(rs,styles[trait]));u.set(href,key_ids.get(rs,marker_ids[trait]))
        u.set('data-variant',rs);u.set('data-trait',trait)
    return original_style(root)

def validate_data(data_dir,results_dir):
    ref=json.loads((TEMPLATES/'reference.json').read_text())
    for name,expected in ref['template_sha256'].items():
        assert hashlib.sha256((TEMPLATES/name).read_bytes()).hexdigest()==expected,name
    clinical=data_dir/'clean_delta_18traits.csv'
    if hashlib.sha256(clinical.read_bytes()).hexdigest()!=ref['clinical_delta_sha256']:
        raise ValueError('Clinical input differs from the approved scatter/heatmap source. Recalculate and review its artist geometry before reuse.')
    data=pd.read_csv(clinical);rows=[]
    for i in range(18):
        for j in range(i):
            sub=data[[TRAITS[i],TRAITS[j]]].dropna();rho,p=spearmanr(sub.iloc[:,0],sub.iloc[:,1])
            rows.append({'row':i,'col':j,'rho':float(rho),'P':float(p)})
    q=bh_adjust([r['P'] for r in rows]);reference=json.loads((TEMPLATES/'clinical_matrix_reference.json').read_text())
    for row,fdr,expected in zip(rows,q,reference):
        row['FDR']=float(fdr);row['stars']='***' if fdr<.001 else '**' if fdr<.01 else '*' if fdr<.05 else ''
        assert row['row']==expected['row'] and row['col']==expected['col']
        assert np.isclose(row['rho'],expected['rho'],atol=1e-12) and np.isclose(fdr,expected['FDR'],atol=1e-12)
        assert row['stars']==expected['stars']
    association=pd.concat([pd.read_csv(data_dir/n,sep='\t') for n in ['luanda_pc15.assoc.txt','bengo_pc0.assoc.txt']]).drop_duplicates('rs').set_index('rs')
    for rs,_ in TRAIT_LOCI:
        actual=association.loc[rs];assert [str(actual['chr']),int(actual['ps'])]==ref['positions'][rs],rs
    (results_dir/'figure3_matrix_verified.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    pd.DataFrame(pairs(),columns=['Variant','Trait']).to_csv(results_dir/'figure3_variant_trait_links.csv',index=False)

def export_svg(root,figures_dir,stem):
    import fitz
    path=figures_dir/(stem+'.svg');path.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    svg=fitz.open(stream=path.read_bytes(),filetype='svg');pdf=fitz.open(stream=svg.convert_to_pdf(),filetype='pdf')
    pdf.save(figures_dir/(stem+'.pdf'))
    pdf[0].get_pixmap(matrix=fitz.Matrix(600/72,600/72),alpha=False).save(figures_dir/(stem+'.png'))
    pdf.close();svg.close();print('Saved '+stem+' in the approved source layout')

def main():
    args=configure(parser(__doc__).parse_args())
    require_files(args.data_dir,['clean_delta_18traits.csv','luanda_pc15.assoc.txt','bengo_pc0.assoc.txt'])
    validate_data(args.data_dir,args.results_dir)
    export_svg(network_svg(),args.figures_dir,'Fig3A_Clinical_Heatmap_Network')
    export_svg(circos_svg(),args.figures_dir,'Fig3B_Circos_360_Concentric')
    export_svg(original_style(ET.parse(TEMPLATES/'Fig3C_Five_Traits_Delta.svg').getroot()),args.figures_dir,'Fig3C_Five_Traits_Delta')

if __name__=='__main__':main()
