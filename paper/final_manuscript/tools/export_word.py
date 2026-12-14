"""Export the master LaTeX to editable Word with native equations and tables.
Requires Pandoc, python-docx, Pillow, pdftoppm; compile manuscript.tex first.
"""
from pathlib import Path
import os,re,json,subprocess,shutil,hashlib
from docx import Document
from docx.shared import Pt,Inches
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from word_math import format_native_math
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
PANDOC=os.environ.get('PANDOC') or shutil.which('pandoc')
if not PANDOC:raise SystemExit('Install Pandoc or set PANDOC to its executable.')
def run(args,**kw):return subprocess.run([PANDOC,*args],check=True,**kw)
def expand(text):
 def f(m):return expand((ROOT/m[1]).with_suffix('.tex').read_text())
 return re.sub(r'\\input\{([^}]+)\}',f,text)
master=(ROOT/'manuscript.tex').read_text()
author_fields=re.search(r'\\author\{\\name ([^\\]+)\\email ([^}]+)\}',master)
assert author_fields,'Named author/email declaration missing'
author_name,author_email=[v.strip() for v in author_fields.groups()]
# Use exactly the bibliography and author/year labels compiled for the LaTeX PDF.
bbl=(ROOT/'manuscript.bbl').read_text()
entries=list(re.finditer(r'\\bibitem\[(.*?)\]\{([^}]+)\}\s*(.*?)(?=\\bibitem|\s*\\end\{thebibliography\})',bbl,re.S))
assert len(entries)==52,len(entries)
citation_labels={}
bib_prose=[]
for entry in entries:
    label,key,reference=entry.groups()
    m=re.match(r'(.*?)\((.*?)\)',label,re.S);assert m,key
    authors,year=m.groups()
    year=re.sub(r'\\natexlab\{([^}]+)\}',r'\1',year).replace('{','').replace('}','')
    citation_labels[key]=(re.sub(r'\s+',' ',authors),year)
    reference=reference.replace(r'\newblock',' ')
    reference=re.sub(r'\\penalty\s*0\s*','',reference)
    reference=re.sub(r'\\doi\{([^}]+)\}',lambda m:r'doi: \texttt{'+m[1]+'}',reference)
    bib_prose.append(re.sub(r'\s+',' ',reference).strip())
parsed_bib=run(['-f','latex','-t','json'],input='\n\n'.join(bib_prose).encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
bib_blocks=json.loads(parsed_bib.stdout)['blocks']
assert len(bib_blocks)==52,len(bib_blocks)
s=expand(master)
body=s.split('\\begin{document}',1)[1].rsplit('\\end{document}',1)[0].replace('\\maketitle','')
labels={m[1]:m[2] for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}',(ROOT/'manuscript.aux').read_text())}
def render_citation(m):
    kind,keys=m.groups()
    values=[citation_labels[key.strip()] for key in keys.split(',')]
    if kind=='p':
        pieces=[];previous=None
        for author,year in values:
            pieces.append(year if author==previous else author+', '+year)
            previous=author
        return '('+'; '.join(pieces)+')'
    return '; '.join(a+' ('+y+')' for a,y in values)
body=re.sub(r'\\cite([pt])\{([^}]+)\}',render_citation,body)
# Use actual typeset reference numbers, including the appendix lettering.
body=re.sub(r'\\ref\{([^}]+)\}',lambda m:labels[m[1]],body)
# Native Word maths; equation numbers are added as ordinary right-aligned text.
number=[0]
def equations(m):
 kind,content=m[1],m[2]
 rr=re.split(r'\\\\\s*\n',content) if kind=='align' else [content]
 out=[]
 for row in rr:
  number[0]+=1
  row=re.sub(r'\\label\{[^}]+\}','',row)
  if kind=='align':row=row.replace('&','')
  out.append('\\['+row.strip()+'\\]')
 return '\n\n'.join(out)
body=re.sub(r'\\begin\{(align|equation)\}(.*?)\\end\{\1\}',equations,body,flags=re.S)
assert number[0]==8,number
body=body.replace(r'\ind',r'\mathbf{1}').replace(r'\A',r'\mathcal{A}').replace(r'\air','AIR-SDI')
# Policy/code remains editable verbatim text.
body=re.sub(r'\\VerbatimInput\[[^]]*\]\{([^}]+)\}',lambda m:'\\begin{verbatim}\n'+(ROOT/m[1]).read_text()+'\\end{verbatim}',body)
body=re.sub(r'\\begin\{Verbatim\}(?:\[[^]]*\])?',r'\\begin{verbatim}',body).replace('\\end{Verbatim}','\\end{verbatim}')
# Figures are lossless vector PDFs in LaTeX, high-resolution PNGs in Word.
for p in (ROOT/'figures').glob('F*.pdf'):
 png=p.with_suffix('.png')
 if not png.exists():subprocess.run(['pdftoppm','-r','240','-singlefile','-png',str(p),str(p.with_suffix(''))],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
body=re.sub(r'\\includegraphics\[[^]]*\]\{([^}]+)\.pdf\}',lambda m:r'\includegraphics[width=6.35in]{'+m[1]+'.png}',body)
body=body.replace('\\inlinefigurecaption{','\\caption{')
# Move longtable captions outside the table, so they cannot become a header cell.
body=re.sub(r'(\\begin\{longtable\}\{[^\n]+\}\n)(\\caption\{[^\n]*\}\\label\{[^}]+\})\\\\\s*\n',r'\2\n\1',body)
# Captions become numbered editable paragraphs; float positioning is a PDF concern.
def caption(m):
 cap,key=m[1],m[2]
 label=('Figure ' if key.startswith('fig:') else 'Table ')+labels[key]+': '
 return '\n\n\\textbf{'+label+'}'+cap+'\n\n'
body=re.sub(r'\\caption\{(.*?)\}\\label\{([^}]+)\}',caption,body,flags=re.S)
body=re.sub(r'\\(?:begin|end)\{(?:table|figure)\}(?:\[[^]]*\])?','',body)
body=re.sub(r'\\(?:centering|small|footnotesize|begingroup|endgroup|FloatBarrier)\b','',body)
body=re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]+\}|\\renewcommand\{\\arraystretch\}\{[^}]+\}','',body)
body=re.sub(r'\\begin\{minipage\}\{[^}]+\}|\\end\{minipage\}','',body)
body=body.replace('\\par\\smallskip','\n\n')
body=re.sub(r'\\shortstack\{([^}]+)\}',lambda m:m[1].replace('\\\\',' '),body)
body=body.replace('\\path{','\\texttt{')
# Simplify paragraph column declarations for the LaTeX reader.
body=re.sub(r'\\begin\{longtable\}\{[^\n]+',lambda m:r'\begin{longtable}{'+('l'*m[0].count('p{') if 'p{' in m[0] else re.search(r'\{([lr]+)\}$',m[0])[1])+'}',body)
body=body.replace('\\endfirsthead','').replace('\\endhead','')
# Remove repeated longtable headers, keeping the first header only.
body=re.sub(r'(\\midrule\s*)\\toprule\n.*?\\midrule\s*',r'\1',body,flags=re.S)
body=re.sub(r'\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}','\n\nSDIREFERENCEBLOCK\n\n',body)
body=body.replace('\\clearpage','')
# Explicit heading numbers survive Word editing without relying on a custom numbering template.
section=[0];sub=[0];appendix=[False]
def headings(m):
 command,star,title=m[1],m[2],m[3]
 if command=='appendix':appendix[0]=True;section[0]=0;return ''
 if star:return '\\'+command+'*{'+title+'}'
 if command=='section':section[0]+=1;sub[0]=0;prefix=chr(64+section[0]) if appendix[0] else str(section[0])
 else:sub[0]+=1;prefix=(chr(64+section[0]) if appendix[0] else str(section[0]))+'.'+str(sub[0])
 return '\\'+command+'*{'+prefix+' '+title+'}'
def heading_match(m):
    class Heading:
        def __getitem__(self,index):
            return (['','appendix','',''] if m[1] else ['',m[4],m[5],m[6]])[index]
    return headings(Heading())
body=re.sub(r'\\(appendix)()()|\\(section|subsection)(\*?)\{([^}]+)\}',heading_match,body)
body=re.sub(r'\\label\{[^}]+\}','',body)
body=re.sub(r'\\paragraph\{([^}]+)\}\s*',lambda m:r'\textbf{'+m[1]+'} ',body)
header=r'''\documentclass{article}
\usepackage{amsmath,amssymb,booktabs,longtable,graphicx,natbib}
\title{Same Meaning, Same Action? Assessing Semantic Decision Invariance in LLM Governance}
\author{Fahad Abdullah}
\begin{document}
\maketitle
\textit{your.email@example.com}
'''
title=re.search(r'\\title\{([^}]+)\}',master)[1]
header=re.sub(r'\\title\{[^}]+\}',lambda m:r'\title{'+title+'}',header)
header=header.replace('Fahad Abdullah',author_name).replace('your.email@example.com',author_email)
export=ROOT/'checks/word_export.tex';export.write_text(header+body+'\n\\end{document}\n')
proc=run(['-f','latex','-t','json',str(export)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
(ROOT/'checks/word_reader.log').write_bytes(proc.stderr)
ast=json.loads(proc.stdout)
for index,block in enumerate(ast['blocks']):
 if block.get('t')=='Para' and any(x.get('t')=='Str' and x.get('c')=='SDIREFERENCEBLOCK' for x in block['c']):
  ast['blocks'][index:index+1]=[{'t':'Header','c':[1,['references',[],[]],[{'t':'Str','c':'References'}]]},{'t':'Div','c':[['refs',[],[['custom-style','Bibliography']]],bib_blocks]}];break
else:raise ValueError('References placeholder missing')
# Captions use the dedicated Word style, without converting figure content to screenshots.
for b in ast['blocks']:
 if b.get('t')=='Para' and b['c'] and b['c'][0].get('t')=='Strong':
  first=' '.join(x.get('c','') for x in b['c'][0]['c'] if x['t']=='Str')
  if first.startswith(('Figure ','Table ')):
   b.update({'t':'Div','c':[['',[],[['custom-style','Caption']]],[{'t':'Para','c':b['c']}]]})
jsonfile=ROOT/'checks/word_export.json';jsonfile.write_text(json.dumps(ast))
with (ROOT/'checks/word_writer.log').open('w') as log:
 run(['-f','json','-t','docx','--standalone','--reference-doc=tools/word_reference.docx','--resource-path=.',str(jsonfile),'-o','manuscript.docx'],stderr=log)
# Word-native table styling, repeated headings, footers and compact bibliography.
doc=Document(ROOT/'manuscript.docx')
author_paragraph=next(p for p in doc.paragraphs if p.text.strip()==author_name)
email_paragraph=next(p for p in doc.paragraphs if p.text.strip()==author_email)
author_paragraph.alignment=0
author_paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.5),WD_TAB_ALIGNMENT.RIGHT)
email_run=author_paragraph.add_run('\t'+author_email);email_run.font.size=Pt(9);email_run.italic=True;email_run.bold=False
email_paragraph._p.getparent().remove(email_paragraph._p)
for p in doc.paragraphs:
 if p._p.xpath('.//w:drawing'):p.paragraph_format.keep_with_next=True
 if not p.text.strip() and not p._p.xpath('.//w:drawing'):p.paragraph_format.keep_with_next=True
 if p.text.strip()==author_email:
  author=next(q for q in doc.paragraphs if q.text.strip()==author_name)
  author._p.addnext(p._p);p.alignment=2;p.paragraph_format.space_after=Pt(8)
  for rr in p.runs:rr.font.size=Pt(9)
 if p.style.style_id=='SourceCode':
  p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1
  for rr in p.runs:rr.font.name='Courier New';rr.font.size=Pt(8)
 if p.text.startswith('A Benchmark construction and policy'):p.paragraph_format.page_break_before=True
 if p.style.name in ['Normal','Body Text','First Paragraph']:p.paragraph_format.widow_control=True
 if p.style.name=='Caption':p.paragraph_format.keep_with_next=p.text.startswith('Table ')
 if p.style.name=='Bibliography':p.paragraph_format.keep_with_next=False
# Keep the short reproduction instructions together, including both commands.
paragraphs=doc.paragraphs
for i,p in enumerate(paragraphs):
 if p.style.name=='Heading 1' and p.text.endswith('Reproducibility materials'):
  end=next((j for j in range(i+1,len(paragraphs)) if paragraphs[j].style.name=='Heading 1'),len(paragraphs))
  for j in range(i,end):
   paragraphs[j].paragraph_format.keep_together=True
   paragraphs[j].paragraph_format.keep_with_next=j<end-1
for table in doc.tables:
 table.autofit=True
 for ri,row in enumerate(table.rows):
  if ri==0:
   el=OxmlElement('w:tblHeader');row._tr.get_or_add_trPr().append(el)
  for cell in row.cells:
   for p in cell.paragraphs:
    p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(1);p.paragraph_format.keep_with_next=False
    for run in p.runs:run.font.size=Pt(8.5)
# Set sensible Word column widths rather than equal-width model IDs or intervals.
widths={1:[.7,1.9,.7,.95,.95,.9],2:[1.5,.65,1.05,1.05,1.05,1.05],4:[1.5,.85,1,.85,1,.9],7:[.5,2.3,.65,.55,.55,1.85],9:[.85,.85,.85,1.8,1.75,.4],11:[1,.7,.8,.9,3.0],16:[1,1.3,1.5,2.6]}
for idx,ww in widths.items():
 table=doc.tables[idx]
 assert len(table.columns)==len(ww),(idx,len(table.columns),ww)
 table.autofit=False
 for col,width in zip(table.columns,ww):col.width=Inches(width)
 for row in table.rows:
  for cell,width in zip(row.cells,ww):cell.width=Inches(width)
for sec in doc.sections:
 footer=sec.footer.paragraphs[0];footer.alignment=1
 fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
native_math_sha256=format_native_math(doc)
doc.save(ROOT/'manuscript.docx')
inputs=[ROOT/'manuscript.tex',ROOT/'references.bib',ROOT/'manuscript.bbl',ROOT/'tools/word_reference.docx',ROOT/'tools/export_word.py',ROOT/'tools/word_math.py',*sorted((ROOT/'sections').glob('*.tex')),*sorted((ROOT/'tables').glob('*.tex')),*sorted((ROOT/'figures').glob('*.tex')),*sorted((ROOT/'figures').glob('F*.png'))]
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
(ROOT/'checks/word_source_manifest.json').write_text(json.dumps({'input_sha256':manifest,'bibliography_source':'manuscript.bbl','reference_entries':len(entries),'citation_labels':citation_labels,'native_math_sha256':native_math_sha256,'output_sha256':hashlib.sha256((ROOT/'manuscript.docx').read_bytes()).hexdigest()},indent=2)+'\n')
print('Exported manuscript.docx with',len(doc.tables),'editable tables and',number[0],'numbered equations.')
