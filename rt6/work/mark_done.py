#!/usr/bin/env python3
"""Вставляет в docx отметку о выполнении пункта ТЗ сразу после его заголовка."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from docx.text.paragraph import Paragraph

DOCX = Path(__file__).resolve().parent.parent / "uploads" / "Техническое задание.docx"
LOG = Path(__file__).resolve().parent / "progress.json"


def add_status(task_id: str, detail: str) -> None:
    doc = Document(DOCX)
    target = None
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text.startswith(task_id + " ") or text == task_id:
            target = paragraph
            break
    if target is None:
        raise SystemExit(f"Пункт {task_id} не найден в документе")

    stamp = datetime.now().strftime("%d.%m.%Y %H:%M")
    new_p = OxmlElement("w:p")
    target._p.addnext(new_p)
    paragraph = Paragraph(new_p, target._parent)

    p_pr = new_p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), "E8F5E9")
    p_pr.append(shading)

    run = paragraph.add_run(f"✔ ВЫПОЛНЕНО {stamp}. {task_id} закрыт. ")
    run.bold = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

    run2 = paragraph.add_run(f"{detail} Доработок не требует.")
    run2.font.size = Pt(10)
    run2.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

    doc.save(DOCX)

    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    log.append({"task": task_id, "time": stamp, "detail": detail})
    LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[docx] {task_id}: отметка добавлена ({stamp}); всего отмечено: {len(log)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Использование: mark_done.py <ID пункта> <описание>")
    add_status(sys.argv[1], sys.argv[2])
