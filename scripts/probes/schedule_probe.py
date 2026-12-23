"""Probe: is the 2027 calendar available from FastF1 yet? (one schedule request)"""
import logging, sys
logging.basicConfig(level=logging.INFO)
import fastf1
fastf1.Cache.enable_cache("data/cache/fastf1")
s = fastf1.get_event_schedule(int(sys.argv[1]) if len(sys.argv) > 1 else 2027, include_testing=True)
cols = ["RoundNumber", "EventName", "Location", "EventFormat", "EventDate", "Session1DateUtc", "Session5DateUtc"]
print(s[cols].to_string())
