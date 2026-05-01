Place normalized bridge files here if you want the tracker to import from local or cloud-synced files.

Apple Health bridge CSV:

```csv
date,sleep_hours,resting_hr,source_timestamp
2026-04-05,8.1,47,2026-04-05T06:10:00-04:00
2026-04-06,7.6,49,2026-04-06T06:05:00-04:00
```

Strava bridge JSON:

```json
[
  {
    "start_date_local": "2026-04-04T15:45:00-04:00",
    "moving_time": 3600,
    "average_heartrate": 148
  }
]
```

The athlete app treats workouts as belonging to the following recovery day so they line up with the next morning's resting heart rate.
