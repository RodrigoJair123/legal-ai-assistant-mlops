from __future__ import annotations

from pathlib import Path
from textwrap import wrap

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


CONTRACT_TEXT = """
CONTRATO DE SERVICIOS PROFESIONALES

Conste por el presente documento el contrato de servicios profesionales que celebran,
de una parte, Comercial Andina S.A.C., identificada con RUC 20481234567, con domicilio
en Lima, a quien en adelante se denominará EL CONTRATANTE; y, de la otra parte,
Rodrigo Alvarez Consultores E.I.R.L., identificada con RUC 20609876543, a quien en
adelante se denominará EL PROVEEDOR.

Objeto del contrato. EL PROVEEDOR se obliga a brindar servicios de análisis documental,
automatización de reportes y soporte técnico para procesos internos del CONTRATANTE.

Vigencia. El contrato inicia el 1 de enero de 2026 y culmina el 31 de diciembre de 2026,
salvo renovación escrita firmada por ambas partes.

Honorarios. EL CONTRATANTE pagará a EL PROVEEDOR un monto total de S/ 12,000 por todo
el servicio, dividido en doce pagos mensuales de S/ 1,000.

Confidencialidad. Las partes se obligan a mantener en reserva la información comercial,
técnica, financiera y legal a la que accedan durante la ejecución del contrato.

Terminación anticipada. Cualquiera de las partes podrá resolver el contrato comunicando
su decisión por escrito con 15 días de anticipación. La terminación no libera a las
partes de las obligaciones de pago o confidencialidad ya generadas.

Jurisdicción. Toda controversia será resuelta por los jueces y tribunales competentes
de Lima, Perú, aplicando la legislación peruana vigente.
"""


DATA_POLICY_TEXT = """
POLÍTICA DE PROTECCIÓN DE DATOS PERSONALES

La presente política regula el tratamiento de datos personales recopilados por LegalTech
Demo S.A.C. en el marco de sus servicios de asesoría documental y gestión de consultas.

Finalidad. Los datos personales se usan para evaluar solicitudes, gestionar servicios,
cumplir obligaciones legales, responder comunicaciones y mantener registros internos
relacionados con la prestación del servicio.

Datos tratados. Se podrán recopilar nombres, documentos de identidad, correos
electrónicos, números telefónicos, direcciones y documentos remitidos por los usuarios.

Base legal. El tratamiento se sustenta en el consentimiento del titular, la ejecución de
una relación contractual y el cumplimiento de obligaciones legales aplicables.

Conservación. Los datos serán conservados durante el tiempo necesario para cumplir la
finalidad declarada y por los plazos exigidos por la normativa peruana.

Derechos del titular. Los titulares pueden solicitar acceso, rectificación, cancelación
u oposición respecto de sus datos personales enviando una comunicación al canal de
atención de LegalTech Demo S.A.C.

Seguridad. La empresa adopta medidas razonables de seguridad administrativa, técnica y
organizativa para reducir riesgos de acceso no autorizado, pérdida o alteración.

Jurisdicción. Las controversias vinculadas con esta política serán atendidas en Lima,
Perú, conforme a la normativa peruana de protección de datos personales.
"""


def write_pdf(path: Path, title: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    margin = 72
    y = height - margin

    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(margin, y, title)
    y -= 30
    pdf.setFont("Helvetica", 10)

    for paragraph in body.strip().splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            y -= 9
            continue
        for line in wrap(paragraph, width=92):
            if y < margin:
                pdf.showPage()
                y = height - margin
                pdf.setFont("Helvetica", 10)
            pdf.drawString(margin, y, line)
            y -= 14
    pdf.save()


def main() -> None:
    write_pdf(
        RAW_DIR / "contrato_servicios_profesionales.pdf",
        "Contrato de Servicios Profesionales",
        CONTRACT_TEXT,
    )
    write_pdf(
        RAW_DIR / "politica_proteccion_datos.pdf",
        "Política de Protección de Datos Personales",
        DATA_POLICY_TEXT,
    )
    print(f"Sample PDFs created in {RAW_DIR}")


if __name__ == "__main__":
    main()

