"""Preserve native Office maths while making the Word layout predictable."""
from hashlib import sha256
import json
import re

from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


DELIMITER_PROPERTIES = ('begChr', 'sepChr', 'endChr', 'grow', 'shp', 'ctrlPr')


def semantic_digest(element):
    """Ignore run splitting and property order, retaining symbols and structure."""
    def canonical(node):
        tag = node.tag.rsplit('}', 1)[-1]
        if tag == 'r':
            return ''.join(t.text or '' for t in node.iter(qn('m:t')))
        if tag in ('rPr', 'ctrlPr'):
            return None
        children = []
        for child in node:
            value = canonical(child)
            if value is None:
                continue
            if isinstance(value, str) and children and isinstance(children[-1], str):
                children[-1] += value
            else:
                children.append(value)
        if tag.endswith('Pr'):
            children.sort(key=lambda value: json.dumps(value, sort_keys=True))
        return [tag, sorted(node.attrib.items()), children]

    value = json.dumps(canonical(element), ensure_ascii=False, sort_keys=True)
    return sha256(value.encode()).hexdigest()


def delimiter_order_is_valid(properties):
    names = [child.tag.rsplit('}', 1)[-1] for child in properties]
    known = [name for name in names if name in DELIMITER_PROPERTIES]
    return known == sorted(known, key=DELIMITER_PROPERTIES.index)


def _plain_letters(run):
    if run.tag != qn('m:r'):
        return None
    style = run.find(qn('m:rPr') + '/' + qn('m:sty'))
    text = run.find(qn('m:t'))
    if (style is not None and style.get(qn('m:val')) == 'p'
            and text is not None and re.fullmatch(r'[A-Za-z]+', text.text or '')
            and run.find(qn('w:rPr')) is None):
        return text
    return None


def format_native_math(document):
    """Return source-math hashes after checking that formatting loses no maths."""
    formulas = list(document.element.body.iter(qn('m:oMath')))
    expected = [semantic_digest(formula) for formula in formulas]
    for formula in formulas:
        # Follow the OOXML property order. In particular, sepChr must precede
        # endChr, or the tested Word-to-PDF renderer loses the right delimiter.
        for properties in formula.iter(qn('m:dPr')):
            ordered = sorted(list(properties), key=lambda child:
                DELIMITER_PROPERTIES.index(child.tag.rsplit('}', 1)[-1])
                if child.tag.rsplit('}', 1)[-1] in DELIMITER_PROPERTIES
                else len(DELIMITER_PROPERTIES))
            for child in ordered:
                properties.remove(child)
                properties.append(child)
        # Keep roman identifiers such as Beta and rep in contiguous runs.
        for parent in formula.iter():
            previous = None
            for child in list(parent):
                text = _plain_letters(child)
                if text is not None and previous is not None:
                    previous.text += text.text
                    parent.remove(child)
                else:
                    previous = text
        # Explicitly retain upright multi-letter operators and roman labels
        # when a renderer otherwise treats them as italic variable names.
        for run in formula.iter(qn('m:r')):
            text = _plain_letters(run)
            if text is not None and len(text.text) > 1:
                properties = run.find(qn('m:rPr'))
                if properties.find(qn('m:nor')) is None:
                    properties.insert(0, OxmlElement('m:nor'))

    paragraphs = document.paragraphs
    displays = [(i, p, p._p.find(qn('m:oMathPara')))
                for i, p in enumerate(paragraphs)
                if p._p.find(qn('m:oMathPara')) is not None]
    assert len(displays) == 8, f'Expected eight display equations, got {len(displays)}'
    style_name = 'SDI Equation'
    style = (document.styles[style_name] if style_name in document.styles
             else document.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH))
    style.base_style = document.styles['Normal']
    style.font.name = 'Cambria Math'
    style.font.size = Pt(10)
    section = document.sections[0]
    width = section.page_width - section.left_margin - section.right_margin
    display_indices = {index for index, _, _ in displays}
    for number, (index, paragraph, display) in enumerate(displays, 1):
        math = display.find(qn('m:oMath'))
        assert math is not None
        display.remove(math)
        paragraph.clear()
        paragraph.style = style
        fmt = paragraph.paragraph_format
        fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fmt.left_indent = fmt.right_indent = fmt.first_line_indent = Pt(0)
        fmt.space_before = fmt.space_after = Pt(6)
        fmt.keep_together = True
        fmt.keep_with_next = index + 1 in display_indices
        fmt.tab_stops.clear_all()
        fmt.tab_stops.add_tab_stop(width // 2, WD_TAB_ALIGNMENT.CENTER)
        fmt.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
        paragraph.add_run().add_tab()
        paragraph._p.append(math)
        paragraph.add_run().add_tab()
        label = paragraph.add_run(f'({number})')
        label.font.name = 'Times New Roman'
        label.font.size = Pt(10)
        label.italic = False
        if index and index - 1 not in display_indices:
            paragraphs[index - 1].paragraph_format.keep_with_next = True
    actual = [semantic_digest(formula)
              for formula in document.element.body.iter(qn('m:oMath'))]
    assert actual == expected, 'Native mathematics changed during Word formatting'
    return expected
