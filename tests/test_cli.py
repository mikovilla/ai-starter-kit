from click.testing import CliRunner

from ai_starter_kit.cli import main


def test_list_command_runs():
    runner = CliRunner()
    result = runner.invoke(main, ["list"])
    assert result.exit_code == 0
    assert "text_processing" in result.output


def test_new_command_copies_template(tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, ["new", "text_processing", "--dest", str(tmp_path)])
    assert result.exit_code == 0
    assert (tmp_path / "text_processing" / "main.py").exists()
    assert (tmp_path / "text_processing" / "requirements.txt").exists()


def test_new_command_unknown_template(tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, ["new", "does-not-exist", "--dest", str(tmp_path)])
    assert result.exit_code != 0
