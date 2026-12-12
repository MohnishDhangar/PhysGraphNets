"""Recovery controls that do not depend on an external archive."""
from pathlib import Path

import pytest

from physgraph.foundation import recovery
from physgraph.foundation.records import digest, publish, read
from physgraph.foundation.trajectory import completion


def test_every_published_completion_must_agree(tmp_path):
    a, b = (tmp_path/p for p in ('prefix', 'suffix'))
    a.mkdir()
    b.mkdir()
    s = a/'segment-00032'
    s.mkdir()
    publish(s/'segment.json', {})
    tip = digest(s/'segment.json')
    roots = [a,b]
    args = roots, 'fixture', [s], tip
    assert not recovery.check_versions(*args)
    with pytest.raises(ValueError, match='incomplete trajectory'):
        recovery.check_versions(*args, complete=True)
    publish(a/'complete.json', completion('fixture', tip))
    with pytest.raises(ValueError, match='contradictory completion'):
        recovery.check_versions(*args)
    # The record cross-check is independent of the payload verification.
    paths=[]
    for step in range(32,6401,32):
        block=a/f'segment-{step:05}'
        block.mkdir(exist_ok=True)
        if block != s:
            (block/'segment.json').write_bytes((s/'segment.json').read_bytes())
        paths.append(block)
    args = roots, 'fixture', paths, tip
    assert recovery.check_versions(*args, complete=True)
    publish(b/'complete.json', completion('fixture', 'wrong tip'))
    with pytest.raises(ValueError, match='contradictory completion'):
        recovery.check_versions(*args, complete=True)
    (b/'complete.json').write_bytes((a/'complete.json').read_bytes())
    with pytest.raises(ValueError, match='duplicate completion'):
        recovery.check_versions(*args, complete=True)


def test_wrong_intermediate_attempt_is_rejected(tmp_path):
    item = tmp_path/'attempt-a'
    item.mkdir()
    publish(item/'prepared.json', dict(status='PREPARED',run_id='abc'))
    publish(item/'start.json', dict(status='RUNNING',start=0,parent=None))
    assert not recovery.check_versions([tmp_path], 'abc', [], None)
    publish(item/'end.json',dict(status='VERSION_COMPLETE',start=0,last=32,tip='missing'))
    with pytest.raises(ValueError, match='version receipt'):
        recovery.check_versions([tmp_path], 'abc', [], None)


def test_writer_preserves_debris_and_excludes_concurrent_writer(tmp_path):
    for name in ('resolved.json.pending', 'complete.json.pending'):
        (tmp_path/name).write_text('aborted')
    with recovery.writer(tmp_path):
        with pytest.raises(BlockingIOError):
            with recovery.writer(tmp_path):
                pytest.fail('second writer')
    with recovery.writer(tmp_path):
        old = list(tmp_path.glob('.interrupted-*'))
        assert len(old)==2 and all(v.read_text()=='aborted' for v in old)


def test_finalization_does_not_step_or_write_prior(tmp_path,monkeypatch):
    prior = tmp_path/'prior'
    prior.mkdir()
    root = tmp_path/'receipt'
    monkeypatch.setattr(recovery.worker, 'configuration', lambda *_: {'case':'stub'})
    monkeypatch.setattr(recovery.worker, 'execute', lambda *a, **k: pytest.fail('unnecessary solve'))
    checks = []

    def fake_chain(d,config,roots,complete=False):
        checks.append(complete)
        return [Path('stub')]*200, 'tip', [], []
    monkeypatch.setattr(recovery, 'chain', fake_chain)
    out = recovery.execute(None, 'fixture', root, prior=[prior])
    assert checks == [False,True]
    assert out == read(root/'complete.json') and out['tip']=='tip'
    assert read(root/'finalization.json')['new_steps']==0
    assert not list(prior.iterdir())
    with pytest.raises(ValueError,match='already complete'):
        recovery.execute(None, 'fixture', root, prior=[prior])
