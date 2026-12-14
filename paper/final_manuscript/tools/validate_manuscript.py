"""Check the editable manuscript package, typesetting, and retained evidence."""
from pathlib import Path
import hashlib,json,re,subprocess,zipfile
import xml.etree.ElementTree as E
from word_math import semantic_digest, delimiter_order_is_valid
R=Path(__file__).resolve().parents[1];checks=[]
def check(name,passed,detail=None):checks.append({'check':name,'passed':bool(passed),'detail':detail})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=(R/'manuscript.tex').read_text();alltex='\n'.join(p.read_text() for d in ['sections','tables'] for p in (R/d).glob('*.tex'))
used={k for s in re.findall(r'\\cite[pt]\{([^}]+)\}',alltex) for k in s.split(',')};bib=set(re.findall(r'@\w+\{([^,]+),',(R/'references.bib').read_text()))
check('52_references_cited',used==bib and len(bib)==52)
template_hashes=json.loads((R/'checks/template_and_bibliography_hashes.json').read_text())
check('official_style_and_verified_bibliography_integrity',all(sha(R/n)==h for n,h in template_hashes.items()))
check('official_type_size_and_style',r'\documentclass[10pt]{article}' in source and r'\usepackage[preprint]{tmlr}' in source and r'\ifdefined\AuthorCopy' not in source)
check('no_margin_or_type_size_reduction',not re.search(r'\\(?:textwidth|textheight|baselinestretch|linespread)\b|\\usepackage(?:\[[^]]*\])?\{geometry\}',source))
check('natural_vertical_spacing',r'\raggedbottom' in source)
check('assistance_and_limitations_retained',all(x in alltex for x in ['Use of generative AI','generator-specific bias','undefined, not zero','fresh holdout']))
meta={}
for stem in ['manuscript']:
 p=R/(stem+'.pdf');text=subprocess.check_output(['pdftotext',str(p),'-']).decode();info=subprocess.check_output(['pdfinfo',str(p)]).decode();log=(R/(stem+'.log')).read_text()
 fail=[l for l in log.splitlines() if re.search(r'Overfull|Missing character|undefined|^!',l,re.I)]
 check(stem+'_typesetting',not fail,fail)
 check(stem+'_references_resolved','??' not in text and '[?]' not in text)
 check(stem+'_no_false_publication_or_draft_status',not any(x in text for x in ['Published in Transactions','Author review draft','Not submitted']))
 check('no_review_or_anonymous_banner',not any(x in text for x in ['Under review as submission','Anonymous authors','Paper under double-blind review']))
 check(stem+'_all_52_typeset',len(re.findall(r'\\bibitem',(R/(stem+'.bbl')).read_text()))==52)
 check(stem+'_all_figures_tables',all(re.search(r'Figure\s+'+str(i)+r'\b',text) for i in range(1,9)) and all(re.search(r'Table\s+'+str(i)+r'\b',text) for i in range(1,18)))
 check('named_identity_matches_word_source','Fahad Abdullah' in text and 'your.email@example.com' in text)
 aux=(R/(stem+'.aux')).read_text();main=re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{(\d+)\}',aux)
 meta[stem]={'pages':int(re.search(r'Pages:\s+(\d+)',info)[1]),'main_end_page':int(main[1]),'sha256':sha(p)}
check('model_id_nonbreaking_source',r'\mbox{\texttt{gemini-3.5-flash-lite}}' in (R/'sections/benchmark.tex').read_text())
model_bbox=subprocess.check_output(['pdftotext','-bbox',str(R/'manuscript.pdf'),'-']).decode()
model_root=E.fromstring(model_bbox)
check('model_id_intact_in_both_provenance_paragraphs',sum(el.tag.endswith('word') and el.text=='gemini-3.5-flash-lite' for el in model_root.iter())>=2)

manifest=json.loads((R/'checks/layout_source_manifest.json').read_text())
replotted={f'figures/{stem}.pdf' for stem in ['F03_empirical_risk_coverage','F04_descriptive_effect_intervals','F05_calibration_limits','F07_illustrative_cases']}
changed=[name for name,digest in manifest.items() if name not in replotted and sha(R/name)!=digest]
check('copied_numerical_inputs_unchanged',not changed,changed)
check('all_plotted_csv_data_unchanged',all(sha(R/p)==h for p,h in manifest.items() if p.endswith('_data.csv')))
# Native Office objects verify that Word is editable rather than a sequence of page images.
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
with zipfile.ZipFile(R/'manuscript.docx') as z:
 check('word_archive_integrity',z.testzip() is None)
 x=E.fromstring(z.read('word/document.xml'))
 tables=x.findall('.//w:tbl',ns);drawings=x.findall('.//w:drawing',ns)
 math=[p for p in x.findall('.//w:p',ns) if (style:=p.find('w:pPr/w:pStyle',ns)) is not None and style.get('{'+ns['w']+'}val')=='SDIEquation']
 check('word_17_editable_tables',len(tables)==17,len(tables))
 check('word_8_figures',len(drawings)==8,len(drawings))
 check('word_8_native_display_equations',len(math)==8 and all(len(p.findall('m:oMath',ns))==1 for p in math),len(math))
 equation_numbers=[''.join(t.text or '' for t in p.findall('w:r/w:t',ns)) for p in math]
 check('word_equation_numbers_and_alignment',equation_numbers==[f'({n})' for n in range(1,9)] and all(
  [(tab.get('{'+ns['w']+'}val'),tab.get('{'+ns['w']+'}pos')) for tab in p.findall('w:pPr/w:tabs/w:tab',ns)]==[('center','4680'),('right','9360')]
  and len(p.findall('w:r/w:tab',ns))==2 for p in math),equation_numbers)
 check('word_delimiter_property_order',all(delimiter_order_is_valid(p) for p in x.findall('.//m:dPr',ns)))
 pp=x.findall('.//w:p',ns)
 bibliography=[p for p in pp if (st:=p.find('w:pPr/w:pStyle',ns)) is not None and st.get('{'+ns['w']+'}val')=='Bibliography']
 check('word_52_bibliography_entries',len(bibliography)==52,len(bibliography))
 text='\n'.join(''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in x.findall('.//w:p',ns))
 check('word_named_identity_and_no_banner','Fahad Abdullah' in text and 'your.email@example.com' in text and not any(x in text for x in ['Under review as submission','Anonymous authors','Paper under double-blind review']))
 check('word_has_final_appendix_and_disclosure','Source-license review' in text and 'Use of generative AI' in text)
 check('word_no_unconverted_refs','SDIREFERENCEBLOCK' not in text and not re.search(r'\\(?:citep|citet|ref|label|begin|end)\{',text))
 row_counts=[len(t.findall('w:tr',ns)) for t in tables]
 tt={t['id']:t for t in json.loads((R/'data/tables.json').read_text())}
 codes=['T01','T02','T03','T04','T10','T15','T07','T06','T08','T09','T14','T11','T12','T13','T16','T17','T05']
 expected=[7 if code=='T03' else len(tt[code]['display_rows'])+1 for code in codes]
 check('word_table_row_counts',row_counts==expected,{'actual':row_counts,'expected':expected})
 check('word_table_headers_exclude_captions',all(not ''.join(t.itertext()).strip().startswith('Table ') for t in [tbl.find('w:tr',ns) for tbl in tables]))
word_sources=json.loads((R/'checks/word_source_manifest.json').read_text())
check('word_native_math_preserved',[semantic_digest(formula) for formula in x.findall('.//m:oMath',ns)]==word_sources['native_math_sha256'],len(word_sources['native_math_sha256']))
check('word_export_uses_current_master_and_assets',all(sha(R/n)==h for n,h in word_sources['input_sha256'].items()))
check('word_output_matches_export_manifest',sha(R/'manuscript.docx')==word_sources['output_sha256'])
check('word_references_from_same_compiled_latex_bibliography',word_sources['bibliography_source']=='manuscript.bbl' and word_sources['reference_entries']==52)
comparison=json.loads((R/'checks/shared_text_comparison.json').read_text())
check('pdf_word_abstract_text_matches',comparison['checks']['abstract_matches'])
check('pdf_word_reference_text_matches',comparison['checks']['all_52_reference_entries_match'])
check('pdf_word_all_citation_groups_match',comparison['checks']['in_text_citations_match'])
check('text_comparison_is_current',comparison['pdf_sha256']==sha(R/'manuscript.pdf') and comparison['word_sha256']==sha(R/'manuscript.docx'))
report={'all_passed':all(c['passed'] for c in checks),'checks':checks,'pdfs':meta,'scope':'Formatting, native Word objects, citations, and preservation of numerical evidence. It does not assess publication acceptance, independent annotation validity, AI-writing detection, or plagiarism similarity scores.'}
(R/'checks/validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'all_passed':report['all_passed'],'checks':len(checks),'failed':[c for c in checks if not c['passed']],'pdfs':meta},indent=2))
raise SystemExit(0 if report['all_passed'] else 1)
