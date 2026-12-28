use std::collections::BTreeMap;

use crate::domain::DomainError;

pub const MAX_JSON_DEPTH: usize = 64;

/// Minimal strict RFC 8259 JSON value with deterministic sorted object keys.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    UInt(u64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn parse(input: &str) -> Result<Self, DomainError> {
        let mut parser = Parser::new(input);
        parser.skip_ws();
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(parser.err("unexpected trailing content after JSON root value"));
        }
        Ok(value)
    }

    pub fn to_json_string(&self) -> Result<String, DomainError> {
        let mut out = String::new();
        self.write_to(&mut out, 0)?;
        Ok(out)
    }

    fn write_to(&self, out: &mut String, depth: usize) -> Result<(), DomainError> {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::UInt(u) => out.push_str(&format!("{u}")),
            JsonValue::Number(n) => {
                if !n.is_finite() {
                    return Err(DomainError::JsonError(format!(
                        "cannot serialize non-finite JSON number: {n}"
                    )));
                }
                let normalized = if *n == 0.0 { 0.0 } else { *n };
                out.push_str(&format!("{normalized}"));
            }
            JsonValue::String(s) => write_escaped_string(s, out),
            JsonValue::Array(items) => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(DomainError::JsonError(
                        "maximum JSON nesting depth exceeded during serialization".to_string(),
                    ));
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out, depth + 1)?;
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(DomainError::JsonError(
                        "maximum JSON nesting depth exceeded during serialization".to_string(),
                    ));
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_to(out, depth + 1)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }

    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, DomainError> {
        match self {
            JsonValue::Object(map) => Ok(map),
            _ => Err(DomainError::JsonError("expected JSON object".to_string())),
        }
    }

    pub fn as_array(&self) -> Result<&[JsonValue], DomainError> {
        match self {
            JsonValue::Array(arr) => Ok(arr),
            _ => Err(DomainError::JsonError("expected JSON array".to_string())),
        }
    }

    pub fn as_str(&self) -> Result<&str, DomainError> {
        match self {
            JsonValue::String(s) => Ok(s.as_str()),
            _ => Err(DomainError::JsonError("expected JSON string".to_string())),
        }
    }

    pub fn as_bool(&self) -> Result<bool, DomainError> {
        match self {
            JsonValue::Bool(b) => Ok(*b),
            _ => Err(DomainError::JsonError("expected JSON boolean".to_string())),
        }
    }

    pub fn as_f64(&self) -> Result<f64, DomainError> {
        match self {
            JsonValue::UInt(u) => Ok(*u as f64),
            JsonValue::Number(n) if n.is_finite() => Ok(*n),
            _ => Err(DomainError::JsonError(
                "expected finite JSON number".to_string(),
            )),
        }
    }

    pub fn as_u64(&self) -> Result<u64, DomainError> {
        const MAX_EXACT_FLOAT_INT: f64 = (1u64 << 53) as f64;
        match self {
            JsonValue::UInt(u) => Ok(*u),
            JsonValue::Number(n)
                if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n < MAX_EXACT_FLOAT_INT =>
            {
                Ok(*n as u64)
            }
            _ => Err(DomainError::JsonError(
                "expected exact non-negative integer".to_string(),
            )),
        }
    }

    pub fn as_usize(&self) -> Result<usize, DomainError> {
        let v = self.as_u64()?;
        usize::try_from(v)
            .map_err(|_| DomainError::JsonError(format!("integer {v} does not fit in usize")))
    }

    pub fn get_req<'a>(
        obj: &'a BTreeMap<String, JsonValue>,
        key: &str,
    ) -> Result<&'a JsonValue, DomainError> {
        obj.get(key)
            .ok_or_else(|| DomainError::JsonError(format!("missing required field `{key}`")))
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: &str) -> DomainError {
        DomainError::JsonError(format!("{msg} at byte {}", self.pos))
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), DomainError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(self.err(&format!("expected '{}'", expected as char))),
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), DomainError> {
        let end = self.pos + literal.len();
        if end <= self.bytes.len() && &self.bytes[self.pos..end] == literal {
            self.pos = end;
            Ok(())
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, DomainError> {
        match self.peek() {
            Some(b'{') => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(self.err("maximum JSON nesting depth exceeded"));
                }
                self.parse_object(depth + 1)
            }
            Some(b'[') => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(self.err("maximum JSON nesting depth exceeded"));
                }
                self.parse_array(depth + 1)
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(self.err("unexpected token")),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, DomainError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            let value = self.parse_value(depth)?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, DomainError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_ws();
            let item = self.parse_value(depth)?;
            items.push(item);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, DomainError> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| self.err("incomplete unicode escape"))?;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| self.err("incomplete unicode escape"))?;
        let mut val: u16 = 0;
        for &b in raw {
            let nibble = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid hex digits in unicode escape")),
            };
            val = (val << 4) | nibble;
        }
        self.pos = end;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, DomainError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| self.err("unterminated escape sequence"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.peek() != Some(b'\\') {
                                return Err(self.err("missing low surrogate escape"));
                            }
                            self.pos += 1;
                            self.expect_byte(b'u')?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low surrogate value"));
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unexpected lone low surrogate"));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid escape character")),
                }
            } else if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("invalid utf-8 sequence"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, DomainError> {
        let start = self.pos;
        let mut is_negative = false;
        let mut is_float = false;
        if self.peek() == Some(b'-') {
            is_negative = true;
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_negative && !is_float {
            if let Ok(u) = raw.parse::<u64>() {
                return Ok(JsonValue::UInt(u));
            }
        }
        let val = raw
            .parse::<f64>()
            .map_err(|_| self.err("failed to parse number"))?;
        if !val.is_finite() {
            return Err(self.err("number overflows finite f64 range"));
        }
        Ok(JsonValue::Number(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_sorted_keys() {
        let parsed =
            JsonValue::parse(r#"{"b":[1,true,null,"\u0041\uD83D\uDE00"],"a":-2.5}"#).unwrap();
        let encoded = parsed.to_json_string().unwrap();
        assert_eq!(encoded, r#"{"a":-2.5,"b":[1,true,null,"A😀"]}"#);
    }

    #[test]
    fn rejects_invalid_tokens_overflow_and_depth() {
        assert!(JsonValue::parse("01").is_err());
        assert!(JsonValue::parse("1.").is_err());
        assert!(JsonValue::parse("[1,]").is_err());
        assert!(JsonValue::parse("1e400").is_err());
        assert!(JsonValue::parse("NaN").is_err());
        assert!(JsonValue::parse("{\"a\":1} extra").is_err());
        assert!(JsonValue::parse(r#""\uD800""#).is_err());
        let deep = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH + 1),
            "]".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(JsonValue::parse(&deep).is_err());

        let exact_max_depth = format!(
            "{}1{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        assert!(JsonValue::parse(&exact_max_depth).is_ok());

        let v1 = JsonValue::parse("9007199254740992").unwrap();
        let v2 = JsonValue::parse("9007199254740993").unwrap();
        assert_eq!(v1.as_u64().unwrap(), 9_007_199_254_740_992);
        assert_eq!(v2.as_u64().unwrap(), 9_007_199_254_740_993);
        assert!(JsonValue::parse("9007199254740993.0")
            .unwrap()
            .as_u64()
            .is_err());
        assert!(JsonValue::parse("18446744073709551616")
            .unwrap()
            .as_u64()
            .is_err());
    }
}
