import os
import tempfile

# Uploads go to a throwaway folder; this must be set before doculens.webapp is imported.
os.environ.setdefault("DOCULENS_WORKSPACE", tempfile.mkdtemp(prefix="doculens-test-"))
