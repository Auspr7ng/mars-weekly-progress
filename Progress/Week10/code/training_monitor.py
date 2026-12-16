"""Use the established file-only dashboard with Week10's active-run manifest."""
import bootstrap
import importlib.util

spec=importlib.util.spec_from_file_location("week7_monitor",bootstrap.WEEK7/"code/training_monitor.py")
module=importlib.util.module_from_spec(spec)
source=(bootstrap.WEEK7/"code/training_monitor.py").read_text(encoding="utf-8")
exec(compile(source.replace("Week7 - Training Monitor","R27 - Training Monitor").replace("Sunday A1 | Week7 Training Monitor","Sunday A1 | R27 Training Monitor"),str(spec.origin),"exec"),module.__dict__)
module.WEEK=bootstrap.WEEK
if __name__=="__main__":module.main()

