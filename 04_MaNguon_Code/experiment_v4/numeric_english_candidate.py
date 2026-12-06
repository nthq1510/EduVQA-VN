"""Đọc riêng số lượng và tên vật trong đáp án tiếng Anh để đối chiếu với đối tượng được hỏi."""
import re
from .scoring import numeric_match

groups = """
strip strips
block blocks
meter meters
time times
oscillation oscillations
slip_ring slip_rings
assembly assemblies
plate plates
valve_assembly valve_assemblies
neutron neutrons
particle particles
molecule molecules
period periods
nucleus nuclei
blade blades
person people
arrow arrows
electron electrons
magnetic_pole magnetic_poles
thermometer thermometers
nucleon nucleons
weight weights
coil coils
""".strip().splitlines()
lexicon = {v.replace('_',' '): i for i,group in enumerate(groups) for v in group.split()}
scalar_count = re.compile(r'([+−-]?\d+(?:[.,]\d+)?)\s+([A-Za-z]+(?: [A-Za-z]+)*)\.?')
prefix = re.compile(r'^approximately\s+(?=[+−-]?(?:\d|[.,]\d))', re.I)

def additional_numeric_match(prediction, reference, policy):
    """Thử chấm số đếm có danh từ tiếng Anh đi kèm và trả về None khi quy tắc bổ sung không áp dụng."""
    body = prefix.sub('', prediction.strip(), count=1)
    candidate = scalar_count.fullmatch(body)
    physical_or_bare = reference['numeric']['unit'] != '1' or not candidate
    if physical_or_bare and body != prediction.strip():
        result = numeric_match(body, reference, policy)
        if result['correct']:
            return dict(result, compatibility_rule='english_approximately')
    if reference['numeric']['unit'] != '1' or not candidate:
        return None
    gold = scalar_count.fullmatch(prefix.sub('', reference['answer'].strip(), count=1))
    if not gold:
        return None
    noun = candidate[2].casefold()
    if noun not in lexicon or lexicon[noun] != lexicon.get(gold[2].casefold()):
        return None
    result = numeric_match(candidate[1], reference, policy)
    if result['correct']:
        return dict(result, compatibility_rule='english_reference_count_noun')
    return None
