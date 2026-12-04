use crate::error::IoError;
use core::fmt;

/// Lightweight AST node for KiCad 8/9 S-Expression files (`.kicad_pcb`, `.kicad_mod`, `.kicad_sch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SExpr {
    Atom(String),
    Str(String),
    List(Vec<SExpr>),
}

impl SExpr {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Atom(s) | Self::Str(s) => Some(s.as_str()),
            Self::List(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        self.as_str()?.parse::<f64>().ok()
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_str()?.parse::<i64>().ok()
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_str()?.parse::<u32>().ok()
    }

    pub fn as_list(&self) -> Option<&[SExpr]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// If this node is a non-empty list `(tag ...)`, returns `Some(tag)`.
    pub fn tag(&self) -> Option<&str> {
        self.as_list()?.first()?.as_str()
    }

    /// Finds the first direct child list matching `(tag ...)`.
    pub fn find_child(&self, tag: &str) -> Option<&[SExpr]> {
        for child in self.as_list()? {
            if child.tag() == Some(tag) {
                return child.as_list();
            }
        }
        None
    }

    /// Iterates over all direct child lists matching `(tag ...)`.
    pub fn children_with_tag<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a [SExpr]> {
        self.as_list()
            .into_iter()
            .flat_map(|items| items.iter())
            .filter_map(move |child| {
                if child.tag() == Some(tag) {
                    child.as_list()
                } else {
                    None
                }
            })
    }

    /// Formats this S-Expression node back into canonical KiCad text.
    pub fn to_kicad_string(&self) -> String {
        let mut out = String::new();
        self.fmt_indented(&mut out, 0);
        out
    }

    fn fmt_indented(&self, out: &mut String, indent: usize) {
        match self {
            Self::Atom(a) => out.push_str(a),
            Self::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        other => out.push(other),
                    }
                }
                out.push('"');
            }
            Self::List(items) => {
                let has_nested_list = items.iter().any(|x| matches!(x, Self::List(_)));
                out.push('(');
                if !has_nested_list || items.len() <= 2 {
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(' ');
                        }
                        item.fmt_indented(out, indent + 1);
                    }
                    out.push(')');
                } else {
                    for (i, item) in items.iter().enumerate() {
                        if i == 0 {
                            item.fmt_indented(out, indent + 1);
                        } else if matches!(item, Self::List(_)) {
                            out.push('\n');
                            for _ in 0..(indent + 1) {
                                out.push('\t');
                            }
                            item.fmt_indented(out, indent + 1);
                        } else {
                            out.push(' ');
                            item.fmt_indented(out, indent + 1);
                        }
                    }
                    out.push('\n');
                    for _ in 0..indent {
                        out.push('\t');
                    }
                    out.push(')');
                }
            }
        }
    }
}

impl fmt::Display for SExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_kicad_string())
    }
}

/// Parses a KiCad S-Expression document into a single root `SExpr` node.
pub fn parse_sexpr(input: &str) -> Result<SExpr, IoError> {
    let mut parser = Parser::new(input);
    parser.skip_ws();
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(IoError::SExprSyntax {
            offset: parser.pos,
            message: "unexpected trailing tokens after root S-expression".to_string(),
        });
    }
    Ok(root)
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

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                b'#' => {
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<SExpr, IoError> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(IoError::SExprSyntax {
                offset: self.pos,
                message: "unexpected end of input".to_string(),
            });
        }
        match self.bytes[self.pos] {
            b'(' => self.parse_list(),
            b'"' => self.parse_string(),
            b')' => Err(IoError::SExprSyntax {
                offset: self.pos,
                message: "unexpected ')'".to_string(),
            }),
            _ => self.parse_atom(),
        }
    }

    fn parse_list(&mut self) -> Result<SExpr, IoError> {
        let start = self.pos;
        self.pos += 1; // consume '('
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err(IoError::SExprSyntax {
                    offset: start,
                    message: "unclosed '('".to_string(),
                });
            }
            if self.bytes[self.pos] == b')' {
                self.pos += 1;
                return Ok(SExpr::List(items));
            }
            items.push(self.parse_value()?);
        }
    }

    fn parse_string(&mut self) -> Result<SExpr, IoError> {
        let start = self.pos;
        self.pos += 1; // consume opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(SExpr::Str(out));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(IoError::SExprSyntax {
                        offset: start,
                        message: "unterminated escape in string".to_string(),
                    });
                }
                match self.bytes[self.pos] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
                self.pos += 1;
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(IoError::SExprSyntax {
            offset: start,
            message: "unterminated string literal".to_string(),
        })
    }

    fn parse_atom(&mut self) -> Result<SExpr, IoError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')' | b'"' => break,
                _ => self.pos += 1,
            }
        }
        Ok(SExpr::Atom(self.src[start..self.pos].to_string()))
    }
}
