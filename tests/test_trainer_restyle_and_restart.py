import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "app" / "static" / "index.html"
STYLES_CSS = ROOT / "app" / "static" / "styles.css"
APP_JS = ROOT / "app" / "static" / "app.js"


def test_index_html_dom_ids_unique():
    html = INDEX_HTML.read_text(encoding="utf-8")
    ids = re.findall(r'\bid="([^"]+)"', html)
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert dupes == [], f"Duplicate DOM IDs found: {dupes}"


def test_trainer_restyle_markup_and_setup_summary():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="trainerRestartBtn"' in html
    assert 'id="trainerRestartModal"' in html
    assert "Restart LoRA Trainer?" in html
    assert "This clears the setup on screen and returns to Step 1." in html
    assert 'id="trainerSetupSummaryCard"' in html
    for sum_id in (
        "trainerSumName",
        "trainerSumTrigger",
        "trainerSumGoal",
        "trainerSumFamilyBadge",
        "trainerSumCheckpoint",
        "trainerSumVae",
        "trainerSumResolution",
        "trainerSumDataset",
    ):
        assert f'id="{sum_id}"' in html
    assert 'class="btn primary" id="saveSetupBtn"' in html
    for step_num in (1, 2, 3, 4):
        assert f"LoRA Trainer · Step {step_num} of 4" in html


def test_trainer_viewport_lock_and_shared_classes_in_css():
    css = STYLES_CSS.read_text(encoding="utf-8")
    for cls in (".flow-head", ".flow-title", ".flow-sub", ".step-card", ".step-card-num"):
        assert cls in css
    assert "body:has(#view-trainer.active)" in css
    assert "#view-trainer .trainer-layout-s4" in css


def test_trainer_restart_and_summary_wired_in_app_js():
    js = APP_JS.read_text(encoding="utf-8")
    for fn in (
        "function syncTrainerRestartButton()",
        "function updateTrainerSetupSummary()",
        "async function computeUniqueRestartProjectName()",
        "async function restartTrainerScreen()",
    ):
        assert fn in js
    assert '{ mode: "trainer", step: 1, project: "" }' in js
    assert "Stop training before restarting." in js
