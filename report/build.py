"""Typeset the course report with vector plates. Run from the repository root."""
import argparse
from io import BytesIO
from pathlib import Path
import os
import re
from html import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from pypdf import PdfReader, PdfWriter, Transformation

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',default='',help="Course-staff accessible GitHub repository URL")
p.add_argument('--out',type=Path,default=ROOT/'report'/'Eight_Samples_Early.pdf')
p.add_argument('--fonts',type=Path,default=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts')
args=p.parse_args()
if args.repo:
    if not re.fullmatch(r"https://github.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+/?",args.repo):
        p.error('Use an actual https://github.com/owner/repository address')
for font,stem in [('Text','cambria'),('Bold','cambriab'),('Italic','cambriai'),('Sans','calibri'),
                  ('Semi','calibrib'),('Light','calibril'),('Title','georgia')]:
    fm.registerFont(TTFont(font,str(args.fonts/(stem+('.ttc' if font=='Text' else '.ttf')))))
fm.registerFontFamily('Text',normal='Text',bold='Bold',italic='Italic',boldItalic='Bold')
fm.registerFontFamily('Sans',normal='Sans',bold='Semi',italic='Sans',boldItalic='Semi')
W,H=612,792
L=54
R=W-L
D=R-L
ink='#182C3C'
body='#202D37'
teal='#00716C'
gray='#526673'
rule='#C4D0D4'
buffer=BytesIO()
c=Canvas(buffer,pagesize=(W,H),pageCompression=1,invariant=1)
TITLE=(ROOT/"report"/"paper.md").read_text(encoding="utf-8-sig").splitlines()[0].removeprefix("# ")
PLATES=[]
marks=[]
page=0
y=0
hexcolor=HexColor


def line(top,color=rule,lw=.6,x=L,to=R):
    c.setStrokeColor(hexcolor(color))
    c.setLineWidth(lw)
    c.line(x,H-top,to,H-top)


def label(x,top,text,font="Sans",size=10,color=ink,align="left",url=None):
    c.setFillColor(hexcolor(color))
    c.setFont(font,size)
    fn=dict(left=c.drawString,right=c.drawRightString,center=c.drawCentredString)[align]
    fn(x,H-top,text)
    width=fm.stringWidth(text,font,size)
    start=x-{"left":0,"right":width,"center":width/2}[align]
    if start < L-1 or start+width > R+1:
        raise ValueError(f"Text exceeds the margin on p. {page}: {text}")
    if url:
        c.linkURL(url,(start,H-top-2,start+width,H-top+size),relative=0,thickness=0)


def para(text,space=7.5,size=11.45,lead=15.35,font='Text',color=body,left=0,extra=0):
    global y
    style=ParagraphStyle('type',fontName=font,fontSize=size,textColor=hexcolor(color),leading=lead,
                         allowWidows=0,allowOrphans=0,splitLongWords=False)
    q=Paragraph(text,style)
    _,h=q.wrap(D-left-extra,900)
    q.drawOn(c,L+left,H-y-h)
    y+=h+space


def head(text):
    global y
    y+=4
    label(L,y+11.6,text,'Semi',13.5,teal)
    y+=19.8


def begin(title):
    global page,y
    page+=1
    marks.append(title)
    if page==1:
        label(L,40,"NYU     ·     CS-GY 6953     ·     Deep Learning","Semi",10.0,gray)
        label(R,40,"Project 3     /     Fall 2026","Semi",10.0,teal,"right")
        line(51)
        label(L,94,TITLE,"Title",33.5,ink)
        label(L,120,subtitle,"Sans",18,teal)
        label(L,145,author,"Semi",11.2,ink)
        code=args.repo or repository
        code_line="Code and results     "+code
        size=min(10.35, D/fm.stringWidth(code_line,"Sans",1))
        label(L,161,code_line,"Sans",size,teal,url=code)
        y=180
    else:
        label(L,36,TITLE,"Italic",10.4,gray)
        label(R,36,sections[page-1],"Semi",9.7,teal,"right")
        line(45)
        label(L,81,title,"Title",21.4,ink)
        y=96


def finish():
    spare=740-y
    print(f"p{page} end {y:.1f}   spare {spare:.1f}")
    if spare < 0:
        raise ValueError(f"Page {page} runs into the footer by {-spare:.1f} points.")
    line(745)
    label(L,763,"Zicheng Zhou","Sans",9.15,gray)
    label(R,763,str(page),"Semi",10.0,ink,"right")
    c.showPage()


def picture(src,caption):
    global y
    y+=5
    pdf=PdfReader(src).pages[0]
    w,h=float(pdf.mediabox.width),float(pdf.mediabox.height)
    scale=D/w
    PLATES.append((page-1,src,scale,L,H-y-scale*h))
    y+=scale*h+4.5
    para(caption,space=10.0,font='Sans',size=9.85,lead=12.35,color='#344E5E')


def table(title,headers,colwidth,rows,bold=None,height=18.3):
    global y
    y+=4
    label(L,y+9,title,'Semi',10.6,ink)
    y+=15
    assert sum(colwidth)==D
    line(y,ink,.8)
    for i,row in enumerate([headers]+rows):
        highlight=(bold==i)
        if highlight:
            c.setFillColor(hexcolor('#EAF5F2'))
            c.rect(L,H-y-height,D,height,fill=1,stroke=0)
        x=L
        for j,(value,w) in enumerate(zip(row,colwidth)):
            font='Semi' if i==0 or highlight else 'Sans'
            color=teal if highlight else (gray if i==0 else body)
            size=9.65 if i==0 else 10.4
            if fm.stringWidth(value,font,size)>w-11:
                raise ValueError(f"Cell exceeds its width on p. {page}: {value}")
            label(x+(6 if j==0 else w-6),y+height*.70,value,font,size,color,'left' if j==0 else 'right')
            x+=w
        y+=height
        line(y,ink if i==len(rows) else rule,.62 if i in (0,len(rows)) else .37)
    y+=7


def note(text):
    para(text,space=7.5,size=9.6,lead=12.05,font='Sans',color=gray)


def link(url,text):
    return f'<a href="{url}" color="{teal}">{text}</a>'


def export():
    c.save()
    raw=PdfReader(buffer)
    writer=PdfWriter()
    for i,src in enumerate(raw.pages):
        dest=writer.add_page(src)
        for j,path,scale,x,yy in PLATES:
            if j==i:
                figure=PdfReader(path).pages[0]
                dest.merge_transformed_page(figure,Transformation().scale(scale).translate(x,yy))
        writer.add_outline_item(marks[i],i)
    writer.add_metadata({'/Title':TITLE+' — '+subtitle,
                         '/Author':'Zicheng Zhou','/Subject':'Deep Learning, Project 3'})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('wb') as f:
        writer.write(f)


def markup(s):
    s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',escape(s,quote=False))
    return re.sub(r'\[([^]]+)\]\((https://[^)]+)\)',lambda m:link(m[2],m[1]),s)


# A level-one heading begins a page. Use the PDF sibling of each Markdown image.
sections=["","Methods","Held-out results","Training range","Phase tests","Error analysis","Adaptive jitter","Discussion"]
tables={
    2:([208,119,107,70],2,18.0),
    3:([106,84,83,82,86,63],2,18.0),
    4:([146,83,84,83,108],4,18.0),
    7:([140,68,79,72,72,73],4,17.2),
}
source=ROOT/"report"/"paper.md"
blocks=source.read_text(encoding="utf-8-sig").strip().split("\n\n")
subtitle=blocks.pop(1).strip("*")
author=blocks.pop(1).replace(" · ","     ·     ")
# The visible link in the Markdown and the PDF share the same source.
repository = re.search(r"\((https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+)\)", blocks.pop(1)).group(1)
for block in blocks:
    text=block.strip()
    if text.startswith("# "):
        if page:
            finish()
        begin(text[2:])
    elif text.startswith("## "):
        head(text[3:])
    elif text.startswith("### "):
        table_title=text[4:]
    elif text.startswith("|"):
        data=[[s.strip() for s in row.strip('|').split('|')] for row in text.splitlines()]
        widths,bold,height=tables[page]
        table(table_title,data[0],widths,data[2:],bold=bold,height=height)
    elif text.startswith("!["):
        image=(source.parent/text.split("](")[1].rstrip(")")).resolve().with_suffix(".pdf")
    elif text.startswith("**Figure "):
        picture(image,markup(text))
    elif text.startswith("> "):
        note(markup(text[2:]))
    elif text.startswith("$$"):
        label(W/2,y+16,text.strip("$"),"Italic",13.7,ink,"center")
        y+=30
    elif re.match(r"^\[\d+\]",text):
        para(markup(text),space=4.1,size=9.35,lead=11.2,font="Sans",color=body)
    else:
        para(markup(text))
finish()
assert page==8 and len(PLATES)==7
export()
