"""Editable planning estimates and Word report generation."""
import io, math
from datetime import datetime, timezone
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import pandas as pd


def estimate_rows(df):
    rows=[]
    if 'Damage Type' not in df: return pd.DataFrame(columns=['Damage type','Detected count','Measured quantity','Unit','Rate (INR/unit)','Crew output (unit/hour)'])
    for label,count in df['Damage Type'].value_counts().items():
        crack='crack' in label.lower() or label.lower() in ('d00','d10')
        # Example values, intentionally editable; actual quantity is not inferred from pixels.
        rows.append({'Damage type':label,'Detected count':int(count),'Measured quantity':0.0,'Unit':'m' if crack else 'm²','Rate (INR/unit)':150.0 if crack else 1200.0,'Crew output (unit/hour)':10.0 if crack else 2.0})
    return pd.DataFrame(rows,columns=['Damage type','Detected count','Measured quantity','Unit','Rate (INR/unit)','Crew output (unit/hour)'])


def calculate(rows, overhead=0., setup_hours=0.):
    out=rows.copy()
    for name in ['Measured quantity','Rate (INR/unit)','Crew output (unit/hour)']:
        out[name]=pd.to_numeric(out[name],errors='coerce').fillna(0).clip(lower=0)
    out['Cost (INR)']=out['Measured quantity']*out['Rate (INR/unit)']
    out['Work hours']=[q/p if p>0 else float('nan') for q,p in zip(out['Measured quantity'],out['Crew output (unit/hour)'])]
    complete=bool(len(out)) and bool((out['Measured quantity']>0).all() and (out['Crew output (unit/hour)']>0).all() and (out['Rate (INR/unit)']>0).all())
    return out, float(out['Cost (INR)'].sum())+overhead, float(out['Work hours'].sum())+setup_hours, complete


def word_report(title, report, repair, df, evidence, location, estimates, total, hours, complete, overhead=0., setup_hours=0., captured_at=None):
    doc=Document(); sec=doc.sections[0]; sec.top_margin=Inches(.65);sec.bottom_margin=Inches(.65);sec.left_margin=Inches(.7);sec.right_margin=Inches(.7)
    style=doc.styles['Normal'];style.font.name='Calibri';style.font.size=Pt(10)
    doc.add_heading('Road damage inspection',0)
    doc.add_paragraph('AI-based road damage detection | Inspection report V2.0')
    doc.add_heading('Inspection details',level=1)
    doc.add_paragraph(f'Mode: {title}\nInspection captured: {captured_at or "Not recorded"}\nReport generated (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}')
    if location and 'lat' in location:
        lat,lon=location['lat'],location['lon'];doc.add_paragraph(f'Latitude: {lat:.6f}   Longitude: {lon:.6f}\nSource: {location.get("source","Phone browser")}\nLocation recorded: {location.get("captured_at","Not recorded")}')
        if location.get('accuracy') is not None: doc.add_paragraph(f'Browser-reported GPS accuracy: {location["accuracy"]:.1f} m')
        doc.add_paragraph(f'Map: https://www.google.com/maps?q={lat},{lon}')
    else: doc.add_paragraph('Location: not provided.')
    doc.add_paragraph('Coordinates describe the supplied inspection location, not a surveyed defect position.')
    doc.add_heading('Detection summary',level=1)
    doc.add_paragraph(f'Detection records: {len(df)}. Counts may include repeat observations; no detection does not establish a sound road.')
    if 'Damage Type' in df and len(df):
        t=doc.add_table(rows=1, cols=2);t.style='Light Shading Accent 1';t.rows[0].cells[0].text='Damage class';t.rows[0].cells[1].text='Records'
        for label,count in df['Damage Type'].value_counts().items():
            c=t.add_row().cells;c[0].text=str(label);c[1].text=str(count)
    doc.add_heading('Repair planning estimate',level=1)
    doc.add_paragraph('Rates are illustrative, editable planning inputs, not a government schedule or quotation. Quantities must be measured on site. Work hours assume sequential work by one crew and exclude curing, weather and closures unless included manually.')
    doc.add_paragraph(f'Mobilisation allowance: INR {overhead:,.2f}; setup hours: {setup_hours:.2f}.')
    doc.add_paragraph(f'{"Estimated" if complete else "PARTIAL / NOT VALIDATED"} cost: INR {total:,.2f}; work hours: {hours:.2f}.')
    if len(estimates):
        t=doc.add_table(rows=1,cols=7);t.style='Light Shading Accent 1'
        for c,s in zip(t.rows[0].cells,['Class','Qty','Unit','Rate','Output/h','INR','Hours']):c.text=s
        for _,r in estimates.iterrows():
            vals=[str(r['Damage type']),f"{r['Measured quantity']:.2f}",str(r['Unit']),f"{r['Rate (INR/unit)']:.2f}",f"{r['Crew output (unit/hour)']:.2f}",f"{r['Cost (INR)']:.2f}",f"{r['Work hours']:.2f}" if math.isfinite(r['Work hours']) else 'Unknown']
            for c,s in zip(t.add_row().cells,vals):c.text=s
    doc.add_heading('Repair recommendations',level=1)
    doc.add_paragraph(repair)
    for i,(label,before,after) in enumerate(evidence):
        doc.add_page_break();doc.add_heading(f'Photo evidence {i+1}',level=1);doc.add_paragraph(str(label))
        t=doc.add_table(rows=2,cols=2);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        for idx,(name,data) in enumerate([('Original — before AI analysis',before),('Annotated — after AI analysis',after)]):
            t.columns[idx].width=Inches(3.4);t.cell(0,idx).text=name
            from PIL import Image
            with Image.open(io.BytesIO(data)) as img: w,h=img.size
            width=min(3.25,4.5*w/h);p=t.cell(1,idx).paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(io.BytesIO(data),width=Inches(width))
        doc.add_paragraph('After analysis is an AI overlay, not a photograph of completed repair.')
    doc.add_page_break();doc.add_heading('Detailed detection report',level=1);doc.add_paragraph(report)
    sec.footer.paragraphs[0].text='AI-generated preliminary assessment | Field verification required'
    out=io.BytesIO();doc.save(out);return out.getvalue()
