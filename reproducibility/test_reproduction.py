"""Tests for the repaired rounding, variant selection and tied-score ROC behavior."""
import unittest
import numpy as np
import pandas as pd
from regenerate_statistics import bh_adjust
from repro_config import FIXED7, select_fixed7
from repro_plot_helpers import roc_points


class ReproductionTests(unittest.TestCase):
    def test_corrected_trait_labels_and_link_counts(self):
        from regenerate_statistics import TRAIT_LOCI
        from collections import Counter
        loci=dict(TRAIT_LOCI)
        expected={'rs57723665':'Reticulocytes','rs61738760':'MCV;MCH;Reticulocytes',
                  'rs168562':'MCV','rs1564897830':'MCH','rs56216150':'MCV'}
        for rs,traits in expected.items():self.assertEqual(loci[rs],traits)
        self.assertEqual(len(loci),21)
        self.assertEqual(Counter(t for v in loci.values() for t in v.split(';')),
                         {'Hb':4,'MCV':5,'MCH':2,'WBC':5,'Reticulocytes':7})

    def test_figure_network_geometry_matches_table_links(self):
        from generate_fig3_panels import network_svg,NS,nums,pairs
        root=network_svg()
        labels={''.join(t.itertext()).strip():np.array([float(t.get('x'))-3.709059,float(t.get('y'))-1.379953])
                for t in root.findall('.//s:text',NS) if ''.join(t.itertext()).strip().startswith('rs')}
        anchors={'Hb':[97.363393,47.779133],'MCV':[116.884755,67.300495],
                 'MCH':[126.645437,77.061176],'WBC':[136.406118,86.821858],
                 'Reticulocytes':[165.688161,116.103901]}
        actual=[]
        for p in root.findall('.//s:path',NS):
            if ' Q ' not in p.get('d','') or 'stroke:' not in p.get('style',''):continue
            q=nums(p.get('d'));trait=min(anchors,key=lambda t:np.linalg.norm(q[0]-anchors[t]))
            rs=min(labels,key=lambda rs:np.linalg.norm(q[-1]-labels[rs]))
            self.assertLess(np.linalg.norm(q[0]-anchors[trait]),.001)
            self.assertLess(np.linalg.norm(q[-1]-labels[rs]),.001)
            actual.append((rs,trait))
        self.assertCountEqual(actual,pairs())
        self.assertNotIn('font-weight: bold',str(__import__('xml.etree.ElementTree',fromlist=['tostring']).tostring(root)))

    def test_circos_markers_use_the_same_23_table_links(self):
        from generate_fig3_panels import circos_svg,NS,pairs,COLORS
        from collections import Counter
        root=circos_svg();uses=[u for u in root.findall('.//s:use',NS) if u.get('data-variant')]
        self.assertCountEqual([(u.get('data-variant'),u.get('data-trait')) for u in uses],pairs())
        self.assertEqual(Counter(u.get('data-trait') for u in uses),{'Hb':4,'MCV':5,'MCH':2,'WBC':5,'Reticulocytes':7})
        for u in uses:
            color='#62467e' if u.get('data-variant') in ['rs34198557','rs16966563'] else COLORS[u.get('data-trait')]
            self.assertIn('fill: '+color,u.get('style'))

    def test_full_precision_before_bh(self):
        p=np.r_[.022964648370372882,np.repeat(.9,20)]
        self.assertAlmostEqual(bh_adjust(p)[0],.48225761577783055)
        self.assertEqual(f'{bh_adjust(p)[0]:.3f}','0.482')
        self.assertNotEqual(f'{bh_adjust(np.round(p,3))[0]:.3f}','0.482')

    def test_bh_matches_known_example_and_preserves_order(self):
        np.testing.assert_allclose(bh_adjust([.04,.01,.03,.2]),[.0533333333333,.04,.0533333333333,.2])

    def test_expanded_summary_still_selects_seven(self):
        ids=FIXED7+['rs12500437','rs34291820','rs2541610']
        out=select_fixed7(pd.DataFrame({'SNP':ids[::-1]}))
        self.assertEqual(list(out.SNP),FIXED7)

    def test_missing_target_variant_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):select_fixed7(pd.DataFrame({'SNP':FIXED7[:-1]}))

    def test_roc_combines_ties(self):
        f,t=roc_points([1,0,1,0],[.5,.5,.5,.5])
        np.testing.assert_array_equal(f,[0,1]);np.testing.assert_array_equal(t,[0,1])
        self.assertEqual(np.trapezoid(t,f),.5)

    def test_original_vector_roc_counts_and_delong_ci(self):
        from generate_published_supp_roc import DATA,rank_metrics
        data=pd.read_csv(DATA)
        expected=[.789,.785,.789,.777,.797,.800,.798,.788,.738,.733,.729,.759]
        expected_ci=[(.71,.87),(.70,.87),(.71,.87),(.70,.86),
                     (.72,.88),(.72,.88),(.72,.88),(.71,.87),
                     (.65,.83),(.64,.82),(.64,.82),(.67,.84)]
        actual=[]
        actual_ci=[]
        for key in ['5_variant_direct','7_variant_integrated','Delta_5_clinical']:
            for model in ['Ridge','LASSO','Support vector machine','Random forest']:
                f,t,auc,lo,hi=rank_metrics(data[(data.Feature_Set==key)&(data.Model==model)].sort_values('Point'))
                self.assertAlmostEqual(float(np.trapezoid(t,f)),auc)
                actual.append(round(auc,3))
                actual_ci.append((round(lo,2),round(hi,2)))
        self.assertEqual(actual,expected)
        self.assertEqual(actual_ci,expected_ci)


if __name__=='__main__':unittest.main()
