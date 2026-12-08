use std::fmt;
use std::io::{self, Write};

pub fn write_line_flush<W: Write>(out: &mut W, line: fmt::Arguments) -> io::Result<()> {
    writeln!(out, "{}", line)?;
    out.flush()
}

pub fn stdout_line(line: fmt::Arguments) -> io::Result<()> {
    write_line_flush(&mut io::stdout().lock(), line)
}

pub fn stderr_line(line: fmt::Arguments) {
    let _ = write_line_flush(&mut io::stderr().lock(), line);
}

#[cfg(test)]
pub struct ClosedPipe;

#[cfg(test)]
impl Write for ClosedPipe {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
    }
}
