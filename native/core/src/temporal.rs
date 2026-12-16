//! Naive local store timestamps. Pure civil-date arithmetic: no Windows clock imports.
//! Unrecognised ISO spellings defer to Python rather than guess at their meaning.
use regex::Regex;
use std::sync::OnceLock;

pub fn offset() -> i64 {
    std::env::args().skip_while(|a| a != "--utc-offset").nth(1)
        .and_then(|v| v.parse().ok()).unwrap_or_else(system_offset)
}

fn system_offset() -> i64 {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        struct Zone {bias:i32,standard_name:[u16;32],standard_date:[u16;8],standard_bias:i32,
            daylight_name:[u16;32],daylight_date:[u16;8],daylight_bias:i32}
        #[link(name="kernel32")]
        extern "system" {fn GetTimeZoneInformation(zone:*mut Zone)->u32;}
        let mut zone:Zone=std::mem::zeroed();
        let kind=GetTimeZoneInformation(&mut zone);
        if kind==u32::MAX{return 0;}
        -(zone.bias as i64+(if kind==2{zone.daylight_bias}else{zone.standard_bias})as i64)*60
    }
    #[cfg(unix)]
    unsafe {
        let time=libc::time(std::ptr::null_mut());let mut local:libc::tm=std::mem::zeroed();
        if libc::localtime_r(&time,&mut local).is_null(){0}else{local.tm_gmtoff as i64}
    }
}

fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yo = y - era * 400;
    let mp = m + if m > 2 { -3 } else { 9 };
    era * 146097 + yo * 365 + yo / 4 - yo / 100 + (153 * mp + 2) / 5 + d - 1 - 719468
}

fn civil(day: i64) -> (i64, i64, i64) {
    let z = day + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yo = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yo + yo / 4 - yo / 100);
    let mp = (5 * doy + 2) / 153;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (yo + era * 400 + i64::from(m <= 2), m, doy - (153 * mp + 2) / 5 + 1)
}

pub fn format(secs: i64, micros: i64) -> Option<String> {
    let (y, m, d) = civil(secs.div_euclid(86400));
    if !(1..=9999).contains(&y) { return None; }
    let rest = secs.rem_euclid(86400);
    Some(format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{micros:06}",
                 rest / 3600, rest % 3600 / 60, rest % 60))
}

/// The common ISO forms accepted by datetime.fromisoformat, converted to this store's clock.
pub fn parse(value: &str, local: bool) -> Option<(i64, i64)> {
    static ISO: OnceLock<Regex> = OnceLock::new();
    let re = ISO.get_or_init(|| Regex::new(concat!(
        r"^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:T([0-9]{2})(?::([0-9]{2}))?(?::([0-9]{2}))?",
        r"(?:[.,]([0-9]+))?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$")).unwrap());
    let c = re.captures(if local { value.trim() } else { value })?;
    let num = |i| c.get(i).map_or(Some(0), |m| m.as_str().parse::<i64>().ok());
    let (y, m, d, h, min, sec) = (num(1)?, num(2)?, num(3)?, num(4)?, num(5)?, num(6)?);
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&d)
        || h > 23 || min > 59 || sec > 59 { return None; }
    let day = days(y, m, d);
    if civil(day) != (y, m, d) { return None; }
    if !local && (c.get(4).is_none() || c.get(8).is_some()) { return None; }
    let fraction = c.get(7).map_or("", |m| m.as_str());
    let micros = format!("{fraction:0<6}").chars().take(6).collect::<String>().parse().ok()?;
    let mut secs = day * 86400 + h * 3600 + min * 60 + sec;
    if let Some(zone) = c.get(8) {
        let z = zone.as_str();
        let zone_offset = if z == "Z" { 0 } else {
            let digits = z[1..].replace(':', "");
            let zh = digits[..2].parse::<i64>().ok()?;
            let zm = digits[2..].parse::<i64>().ok()?;
            if zh > 23 || zm > 59 { return None; }
            (zh * 3600 + zm * 60) * if z.starts_with('-') { -1 } else { 1 }
        };
        secs += offset() - zone_offset;
    }
    Some((secs, micros))
}

pub fn normalize(value: &str, local: bool) -> Option<String> {
    let (s, us) = parse(value, local)?;
    format(s, us)
}

pub fn window(value: &str) -> Option<(String, String)> {
    let (first, last) = value.split_once("..").unwrap_or((value, value));
    let (a, us) = parse(first, true)?;
    let (b, vs) = parse(if last.is_empty() { first } else { last }, true)?;
    Some((format(a - 7 * 86400, us)?, format(b + 8 * 86400, vs)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_round_trip_and_invalid_dates() {
        for value in ["0001-01-01T00:00:00", "1900-02-28T12:34:56", "2000-02-29T23:59:59",
                      "2024-02-29T00:00:00", "9999-12-31T23:59:59"] {
            assert_eq!(normalize(value, false), Some(format!("{value}.000000")));
        }
        for value in ["1900-02-29T00:00:00", "2026-02-29T00:00:00", "2026-01-01T24:00:00",
                      "2026-13-01T00:00:00", "2026-01-00T00:00:00"] {
            assert_eq!(normalize(value, false), None);
        }
    }

    #[test]
    fn padded_window_crosses_leap_month_and_year() {
        assert_eq!(window("2024-03-01"), Some(("2024-02-23T00:00:00.000000".into(),
            "2024-03-09T00:00:00.000000".into())));
        assert_eq!(window("2026-01-01..2026-01-03"), Some(("2025-12-25T00:00:00.000000".into(),
            "2026-01-11T00:00:00.000000".into())));
    }

    #[test]
    fn fractions_offsets_and_store_clock() {
        assert_eq!(normalize("2026-01-01T10:00:00.1234567", false),
            Some("2026-01-01T10:00:00.123456".into()));
        assert_eq!(normalize("2026-01-01", false), None);
        assert_eq!(normalize(" 2026-01-01T00:00:00 ", false), None);
        assert_eq!(normalize("2026-01-01T00:00:00+09:00", false), None);
        let (t, us) = parse("2026-01-01T00:00:00+09:00", true).unwrap();
        assert_eq!(format(t - offset(), us), Some("2025-12-31T15:00:00.000000".into()));
        assert_eq!(normalize("2026-01-01T00:00:00+९९:००", true), None);
    }
}
