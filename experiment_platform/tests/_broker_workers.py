def pause_after_git(root, pipe):
    from cognitive_core.broker.service import Lab
    with Lab.open(root) as lab:
        def pause(intent):
            pipe.send(intent)
            pipe.recv()
        lab.promote("release", key="crash", after_git=pause)
