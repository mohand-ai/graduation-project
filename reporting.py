import io,json
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
def make_report(results):
    buf=io.BytesIO()
    styles=getSampleStyleSheet()
    story=[Paragraph("Neuropsychiatric Research Prototype",styles["Title"]),
           Paragraph("Educational research output only. Not a diagnosis or clinical report.",styles["Normal"])]
    for name,value in results.items():
        story.extend([Spacer(1,12),Paragraph(escape(str(name)),styles["Heading2"])])
        for line in json.dumps(value,indent=2,ensure_ascii=True,default=str).splitlines():
            story.append(Paragraph(escape(line),styles["BodyText"]))
    SimpleDocTemplate(buf).build(story)
    return buf.getvalue()
