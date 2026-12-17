"""Apply the wider, value-informed tactical search to the same combined controller.
All noncombat stages and precedence are those of fusionB."""

import candidate_skimA as W
import compose25 as C


def recipe():
    q = C.build(False)
    q.name = "fusionD"
    q.active_search = C.fingerprint(W.recipe())

    return q


class Policy(C.Policy):
    def __init__(self, spec, decoder):
        super().__init__(spec, decoder)
        cfg = W.recipe()
        assert C.fingerprint(cfg) == spec.active_search and list(self.parts) == [
            "copy",
            "combat",
            "finish",
        ]
        self.parts["combat"] = W.Policy(cfg, decoder)
