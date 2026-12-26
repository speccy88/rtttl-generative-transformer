"""Bounded owned Linux O_DIRECT checkpoint I/O; no buffered fallback.

Alignment/identity principles match the reviewed strict direct-wheel installer.
Only the explicit exploratory trainer opts in. No model loading or device
work here, except the caller-provided torch save/load operations.
"""
from __future__ import annotations
import ctypes
import fcntl
import hashlib
import io
import mmap
import os
from pathlib import Path
import stat
import struct
WINDOW=4*1024**2
READ_LIMIT=32*1024**2
MAX_STATE=128*1024**2
STATX_DIOALIGN=0x2000
AT_EMPTY_PATH=0x1000
SCHEMA="linux-odirect-sha256-v1"
class DirectRefusal(ValueError):pass
def require(ok,code):
    if not ok:raise DirectRefusal(code)
def align_up(n,a):return (n+a-1)//a*a
def alignment(fd):
    require(hasattr(os,"O_DIRECT") and fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT,"direct-flag")
    libc=ctypes.CDLL(None,use_errno=True)
    require(hasattr(libc,"statx"),"direct-statx-unavailable")
    sx=libc.statx;sx.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_uint,ctypes.c_void_p];sx.restype=ctypes.c_int
    info=ctypes.create_string_buffer(256)
    require(sx(fd,b"",AT_EMPTY_PATH,STATX_DIOALIGN,ctypes.byref(info))==0,"direct-statx-failed")
    require(struct.unpack_from("=I",info.raw,0)[0]&STATX_DIOALIGN,"direct-align-unreported")
    mem,off=struct.unpack_from("=II",info.raw,152)
    require(mem>0 and off>0 and not mem&(mem-1) and not off&(off-1) and mmap.PAGESIZE%mem==0 and WINDOW%off==0,"direct-align-unsupported")
    return mem,off
def owned_stat(s):
    require(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and s.st_nlink==1 and stat.S_IMODE(s.st_mode)==0o600,"direct-file-identity")
    return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink)
def delete_owned(path,identity):
    path=Path(path);parent=path.parent
    require(parent.is_absolute() and parent.resolve()==parent,"direct-cleanup-parent")
    dfd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        ps=os.fstat(dfd);pls=parent.lstat()
        require((ps.st_dev,ps.st_ino)==(pls.st_dev,pls.st_ino) and stat.S_ISDIR(ps.st_mode) and ps.st_uid==os.getuid() and stat.S_IMODE(ps.st_mode)==0o700,"direct-cleanup-parent")
        require(owned_stat(os.stat(path.name,dir_fd=dfd,follow_symlinks=False))==owned_stat(identity),"direct-cleanup-identity")
        os.unlink(path.name,dir_fd=dfd);os.fsync(dfd)
    finally:os.close(dfd)
def direct_open(path,flags):
    path=Path(path);require(path.is_absolute() and path.resolve()==path and hasattr(os,"O_DIRECT"),"direct-canonical-path")
    try:return os.open(path,flags|os.O_DIRECT|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    except OSError as e:raise DirectRefusal("direct-open-refused") from e
class Buffer:
    def __init__(self,fd):
        self.mem_align,self.offset_align=alignment(fd)
        self.buf=mmap.mmap(-1,WINDOW)
        if ctypes.addressof(ctypes.c_char.from_buffer(self.buf))%self.mem_align:
            self.buf.close();raise DirectRefusal("direct-buffer-alignment")
    def close(self):self.buf.close()
class DirectWriter:
    """Sequential torch.save file object. Exact tail/durability only on finish."""
    def __init__(self,path):
        self.path=Path(path);self.fd=direct_open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
        self.identity=os.fstat(self.fd);self.buf=None;self.n=0;self.written=0;self.finished=False;self.hash=hashlib.sha256()
        try:owned_stat(self.identity);self.buf=Buffer(self.fd)
        except BaseException:
            self.close();delete_owned(self.path,self.identity);raise
    def writable(self):return True
    def seekable(self):return False
    def tell(self):return self.n
    def write(self,data):
        require(not self.finished and self.fd is not None,"direct-finished")
        v=memoryview(data)
        try:
            require(v.ndim==1 and v.itemsize==1 and v.c_contiguous and self.n+v.nbytes<=MAX_STATE,"direct-write-limit")
            p=0
            while p<len(v):
                used=self.n-self.written;take=min(WINDOW-used,len(v)-p)
                piece=v[p:p+take]
                try:self.buf.buf[used:used+take]=piece;self.hash.update(piece)
                finally:piece.release()
                self.n+=take;p+=take
                if self.n-self.written==WINDOW:self._write(WINDOW)
            return v.nbytes
        finally:v.release()
    def _write(self,n):
        v=memoryview(self.buf.buf)[:n]
        try:
            try:w=os.pwritev(self.fd,[v],self.written)
            except OSError as e:raise DirectRefusal("direct-write-refused") from e
            require(w==n,"direct-short-write")
        finally:v.release()
        self.written+=n
    def flush(self):
        # Already aligned full windows are durable on flush; final unaligned
        # logical tail is written only by explicit finish after torch.save.
        require(self.fd is not None,"direct-closed");os.fsync(self.fd)
    def finish(self):
        require(not self.finished and 0<self.n<=MAX_STATE,"direct-finished")
        tail=self.n-self.written
        if tail:
            aligned=align_up(tail,self.buf.offset_align)
            self.buf.buf[tail:aligned]=b"\0"*(aligned-tail)
            self._write(aligned)
        os.ftruncate(self.fd,self.n);os.fsync(self.fd)
        now=os.fstat(self.fd);ls=self.path.lstat()
        require(owned_stat(now)==owned_stat(self.identity)==owned_stat(ls) and now.st_size==ls.st_size==self.n,"direct-final-identity")
        self.finished=True
        return self.hash.hexdigest()
    def close(self):
        if self.buf:self.buf.close();self.buf=None
        if self.fd is not None:os.close(self.fd);self.fd=None
class DirectReader(io.RawIOBase):
    def __init__(self,path):
        super().__init__();self.path=Path(path);self.fd=direct_open(self.path,os.O_RDONLY);self.buf=None
        try:
            self.identity=os.fstat(self.fd);owned_stat(self.identity)
            require(0<self.identity.st_size<=MAX_STATE,"direct-read-size")
            self.size=self.identity.st_size;self.pos=0;self.cached=-1
            self.buf=Buffer(self.fd);self.verify_unchanged()
        except BaseException:self.close();raise
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,p,whence=0):
        p=p if whence==0 else self.pos+p if whence==1 else self.size+p if whence==2 else -1
        require(type(p) is int and 0<=p<=self.size,"direct-seek");self.pos=p;return p
    def _window(self,start):
        require(start%WINDOW==0 and start<self.size,"direct-window")
        if start==self.cached:return
        v=memoryview(self.buf.buf)
        try:
            try:n=os.preadv(self.fd,[v],start)
            except OSError as e:raise DirectRefusal("direct-read-refused") from e
        finally:v.release()
        require(n==min(WINDOW,self.size-start),"direct-short-read")
        self.cached=start
    def readinto(self,target):
        v=memoryview(target)
        try:
            require(v.ndim==1 and v.itemsize==1 and v.c_contiguous and not v.readonly and len(v)<=READ_LIMIT,"direct-read-limit")
            n=min(len(v),self.size-self.pos);done=0
            while done<n:
                start=self.pos//WINDOW*WINDOW;self._window(start)
                off=self.pos-start;take=min(n-done,WINDOW-off)
                source=memoryview(self.buf.buf)[off:off+take]
                try:v[done:done+take]=source
                finally:source.release()
                self.pos+=take;done+=take
            return done
        finally:v.release()
    def read(self,n=-1):
        n=max(0,min(self.size-self.pos,n if n>=0 else self.size-self.pos))
        require(n<=READ_LIMIT,"direct-read-limit")
        out=bytearray(n);read=self.readinto(out)
        require(read==n,"direct-short-read")
        return bytes(out)
    def verify_unchanged(self):
        now=os.fstat(self.fd);ls=self.path.lstat()
        require(owned_stat(now)==owned_stat(ls)==owned_stat(self.identity),"direct-read-drift")
        require((now.st_size,now.st_mtime_ns,now.st_ctime_ns)==(ls.st_size,ls.st_mtime_ns,ls.st_ctime_ns)==(self.identity.st_size,self.identity.st_mtime_ns,self.identity.st_ctime_ns),"direct-read-content-drift")
    def close(self):
        if getattr(self,"buf",None):self.buf.close();self.buf=None
        if getattr(self,"fd",None) is not None:os.close(self.fd);self.fd=None
        super().close()
def hash_reader(reader):
    reader.seek(0);h=hashlib.sha256()
    while reader.tell()<reader.size:h.update(reader.read(min(WINDOW,reader.size-reader.tell())))
    reader.verify_unchanged();reader.seek(0)
    return h.hexdigest()
def sha256_owned(path):
    with DirectReader(path) as reader:return hash_reader(reader)
def save_direct_state(path,state,save_fn):
    w=DirectWriter(path)
    try:
        save_fn(state,w);sha=w.finish();w.close()
        with DirectReader(path) as reader:
            require(owned_stat(reader.identity)==owned_stat(w.identity) and reader.size==w.n and hash_reader(reader)==sha,"direct-readback-sha")
        return sha
    except BaseException:
        w.close();delete_owned(path,w.identity);raise
