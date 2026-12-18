"""Lance la suite de tests officielle des opérateurs Acetone, avec moins d'exemples Hypothesis."""
import os, sys
import hypothesis
from hypothesis import settings, HealthCheck

settings.register_profile("fast", max_examples=12, deadline=None, derandomize=True,
                          suppress_health_check=list(HealthCheck))
import aidge_export_acetone.tests.operators.settings  # noqa: F401  (charge le profil officiel une seule fois)
settings.load_profile("fast")

import pytest
os.chdir(os.path.expanduser("~/aidge_review"))
sys.exit(pytest.main(["--pyargs", "aidge_export_acetone.tests.operators", "-k", "not cpp",
                      "-q", "-p", "no:cacheprovider", "-rf", "--tb=line", "-W", "ignore"]))
