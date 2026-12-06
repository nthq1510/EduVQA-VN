"""Chấm lại các checkpoint từng epoch bằng bộ chấm tiếng Anh bản 3 rồi xuất adapter được chọn vào best_v3."""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'04_MaNguon_Code'))
from experiment_v4.metrics import score_rows  # noqa: E402
from experiment_v4.scoring import CANDIDATE_V3_SCORER  # noqa: E402


def digest(path):
    """Tính SHA-256 của tệp dùng để kiểm tra bộ trọng số."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(run, rows):
    """Đọc các vòng học đã lưu và lập bảng điểm Validation, báo lỗi nếu không có bản ghi."""
    out = []
    for meta in sorted((run/'epochs').glob('epoch-[0-9][0-9][0-9].json')):
        epoch = int(meta.stem.split('-')[1])
        pred = json.loads(meta.with_name(f'epoch-{epoch:03d}.validation_predictions.json').read_text())
        n = lambda rep: sum(bool(s['primary_correct']) for s in rep['scores'])
        out.append({'epoch': epoch, 'checkpoint': json.loads(meta.read_text())['checkpoint'],
                    'r4': n(score_rows(rows, pred)),
                    'v3': n(score_rows(rows, pred, scorer_revision=CANDIDATE_V3_SCORER, reference_language='en'))})
    if not out:
        raise SystemExit('No epoch records found.')
    return out


def choose(entries):
    """Chọn vòng có điểm v3 cao nhất, ưu tiên điểm r4 rồi vòng sớm hơn khi hòa."""
    return max(entries, key=lambda e: (e['v3'], e['r4'], -e['epoch']))


def export(run, best):
    """Kiểm tra bản lưu của vòng được chọn rồi chép bộ trọng số sang thư mục đích."""
    source = run/'recovery'/best['checkpoint']
    manifest = json.loads((source/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if name.startswith('adapter/') and digest(source/name) != expected:
            raise SystemExit(f'Checkpoint file changed: {name}')
    target = run/'best_v3'
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source/'adapter', target)
    return target


def main():
    """So các vòng học trên Validation và in bảng chỉ rõ vòng được chọn theo bộ chấm v3."""
    run, data = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [r for r in json.loads(data.read_text()) if r['split'] == 'validation']
    entries = table(run, rows)
    best = choose(entries)
    target = export(run, best)
    (target/'selection_v3.json').write_text(json.dumps({'scorer': CANDIDATE_V3_SCORER, 'selected': best,
        'tie_break': 'v3, then r4, then earlier epoch', 'epochs': entries}, indent=1))
    for e in entries:
        print(f"epoch {e['epoch']:2d}: r4 {e['r4']:3d}  v3 {e['v3']:3d}{'  <- best_v3' if e is best else ''}")


if __name__ == '__main__':
    main()
