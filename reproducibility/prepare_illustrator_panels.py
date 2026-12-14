"""Split regenerated SVG figures into vector panels for native Illustrator assembly."""
from pathlib import Path
import copy,json,re,shutil
import xml.etree.ElementTree as E
from repro_config import parser,configure
NS={'s':'http://www.w3.org/2000/svg'};S='{'+NS['s']+'}'
E.register_namespace('',NS['s']);E.register_namespace('xlink','http://www.w3.org/1999/xlink')
HEIGHTS={1:382.360,2:299.863,3:243.101,4:400.842,5:201.393,6:442.997,7:243.101,8:260.380,9:214.132}
def prepare(folder):
    folder=Path(folder);target=folder/'Illustrator_Panels';target.mkdir(exist_ok=True)
    plan=[]
    for number in range(1,10):
        files=list(folder.glob(f'eFigure{number}_*.svg'))
        if len(files)!=1:raise ValueError(f'Expected one source SVG for eFigure {number}: {files}')
        root=E.parse(files[0]).getroot();view=list(map(float,root.get('viewBox').split()))
        figure=root.find('s:g',NS)
        components=[x for x in figure if x.get('id','').startswith(('axes_','legend_','text_'))]
        assert components,number
        definitions=[];seen=set()
        for defs in root.iter(S+'defs'):
            for child in defs:
                key=child.get('id') or E.tostring(child)
                if key not in seen:definitions.append(copy.deepcopy(child));seen.add(key)
        parts=[];sub=target/f'eFigure_{number}';sub.mkdir(exist_ok=True)
        for i,component in enumerate(components):
            panel=copy.deepcopy(root)
            for child in list(panel):panel.remove(child)
            defs=E.SubElement(panel,S+'defs')
            for child in definitions:defs.append(copy.deepcopy(child))
            item=copy.deepcopy(component)
            parents={child:parent for parent in item.iter() for child in parent}
            for child in list(item.iter(S+'defs')):parents[child].remove(child)
            panel.append(item)
            name=f'panel_{i+1:02d}_{component.get("id")}.svg'
            E.ElementTree(panel).write(sub/name,encoding='utf-8',xml_declaration=True)
            parts.append({'file':f'eFigure_{number}/{name}','name':component.get('id')})
        plan.append({'number':number,'width':240.945 if number in [5,9] else 496.063,
                     'height':HEIGHTS[number],'source_width':view[2],'source_height':view[3],'parts':parts})
    (target/'assembly_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('assemble_supplementary.jsx'),target)
    return target
if __name__=='__main__':
    args=configure(parser(__doc__).parse_args());print(prepare(args.figures_dir))
