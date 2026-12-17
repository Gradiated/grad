//! Numeric five-field UTC cron. The day-of-week field accepts both 0 and 7
//! for Sunday. Two explicitly restricted day fields match either day.
use super::{Result, StoreError};
use std::collections::BTreeSet;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

fn number(raw: &str, min: u8, max: u8) -> Result<u8> {
    if raw.len() > 2 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StoreError::InvalidFilter);
    }
    raw.parse::<u8>()
        .ok()
        .filter(|n| (min..=max).contains(n))
        .ok_or(StoreError::InvalidFilter)
}

fn field(text: &str, min: u8, max: u8) -> Result<BTreeSet<u8>> {
    let mut values = BTreeSet::new();
    for item in text.split(',') {
        let (range, step) = match item.split_once('/') {
            Some((r, s)) => (r, number(s, 1, 59)?),
            None => (item, 1),
        };
        let (start, end) = if range == "*" {
            (min, max)
        } else if let Some((a, b)) = range.split_once('-') {
            (number(a, min, max)?, number(b, min, max)?)
        } else {
            let value = number(range, min, max)?;
            (value, if item.contains('/') { max } else { value })
        };
        if end < start {
            return Err(StoreError::InvalidFilter);
        }
        values.extend((start..=end).step_by(step.into()));
    }
    Ok(values)
}

fn after(schedule: &str, instant: OffsetDateTime) -> Result<OffsetDateTime> {
    if schedule.len() > 120 {
        return Err(StoreError::InvalidFilter);
    }
    let [minute, hour, day, month, weekday]: [&str; 5] = schedule
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| StoreError::InvalidFilter)?;
    let minutes = field(minute, 0, 59)?;
    let hours = field(hour, 0, 23)?;
    let days = field(day, 1, 31)?;
    let months = field(month, 1, 12)?;
    let mut weekdays = field(weekday, 0, 7)?;
    if weekdays.remove(&7) {
        weekdays.insert(0);
    }
    let either = !day.starts_with('*') && !weekday.starts_with('*');
    let mut date = instant.date();
    for _ in 0..5 * 366 {
        let dom = days.contains(&date.day());
        let dow = weekdays.contains(&date.weekday().number_days_from_sunday());
        let matches = if either { dom || dow } else { dom && dow };
        if matches && months.contains(&(date.month() as u8)) {
            for &h in &hours {
                for &m in &minutes {
                    let fire = date
                        .with_hms(h, m, 0)
                        .map_err(|_| StoreError::InvalidFilter)?
                        .assume_utc();
                    if fire > instant {
                        return Ok(fire);
                    }
                }
            }
        }
        date = date.next_day().ok_or(StoreError::InvalidFilter)?;
    }
    Err(StoreError::InvalidFilter)
}

pub fn next_fire(schedule: &str) -> Result<String> {
    after(schedule, OffsetDateTime::now_utc())?
        .format(&Rfc3339)
        .map_err(|_| StoreError::InvalidFilter)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weekly_and_calendar_rules() {
        let parse = |s| OffsetDateTime::parse(s, &Rfc3339).unwrap();
        let start = parse("2026-03-01T00:00:00Z");
        for weekday in ["0", "7"] {
            assert_eq!(
                after(&format!("0 0 * * {weekday}"), start).unwrap(),
                parse("2026-03-08T00:00:00Z")
            );
        }
        assert_eq!(
            after("0 2 15 * 1", start).unwrap(),
            parse("2026-03-02T02:00:00Z")
        );
        assert_eq!(
            after("*/5 * * * *", start).unwrap(),
            parse("2026-03-01T00:05:00Z")
        );
        assert_eq!(
            after("0 0 29 2 *", start).unwrap(),
            parse("2028-02-29T00:00:00Z")
        );
        for invalid in [
            "0 0 31 2 *",
            "0 0 * * MON",
            "0 0 * * 8",
            "*/0 * * * *",
            "* * * * * *",
            "0 0 1-3/2/3 * *",
        ] {
            assert!(after(invalid, start).is_err());
        }
    }
}
