// Package cuda is the part of NVIDIA's driver API that goin uses, called without cgo: the driver's library is
// opened when a device is, so the program builds and runs on a machine without one.
package cuda

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

var api struct {
	init, deviceGet, deviceGetCount, deviceGetName, deviceGetAttribute, contextRetain, contextRelease,
	contextSetCurrent, memInfo, alloc, free, upload, uploadAsync, copy, download, fill, moduleLoad, moduleUnload,
	moduleGetFunction, streamCreate, streamDestroy, streamSync, streamWaitEvent, eventCreate, eventDestroy,
	eventRecord, launch, errorName, pin, unpin, downloadAsync uintptr
}

var bind = sync.OnceValue(func() error {
	lib, err := purego.Dlopen("libcuda.so.1", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return fmt.Errorf("no NVIDIA driver: %w", err)
	}
	for name, f := range map[string]*uintptr{
		"cuInit": &api.init, "cuDeviceGet": &api.deviceGet, "cuDeviceGetCount": &api.deviceGetCount,
		"cuDeviceGetName": &api.deviceGetName, "cuDeviceGetAttribute": &api.deviceGetAttribute,
		"cuDevicePrimaryCtxRetain": &api.contextRetain, "cuDevicePrimaryCtxRelease_v2": &api.contextRelease,
		"cuCtxSetCurrent": &api.contextSetCurrent, "cuMemGetInfo_v2": &api.memInfo, "cuMemAlloc_v2": &api.alloc,
		"cuMemFree_v2": &api.free, "cuMemcpyHtoD_v2": &api.upload, "cuMemcpyHtoDAsync_v2": &api.uploadAsync,
		"cuMemcpyDtoH_v2": &api.download, "cuMemcpyDtoDAsync_v2": &api.copy, "cuMemsetD32Async": &api.fill, "cuModuleLoadData": &api.moduleLoad,
		"cuModuleUnload": &api.moduleUnload, "cuModuleGetFunction": &api.moduleGetFunction,
		"cuStreamCreate": &api.streamCreate, "cuStreamDestroy_v2": &api.streamDestroy,
		"cuStreamSynchronize": &api.streamSync, "cuStreamWaitEvent": &api.streamWaitEvent,
		"cuEventCreate": &api.eventCreate, "cuEventDestroy_v2": &api.eventDestroy,
		"cuMemHostRegister_v2": &api.pin, "cuMemHostUnregister": &api.unpin, "cuMemcpyDtoHAsync_v2": &api.downloadAsync,
		"cuEventRecord": &api.eventRecord, "cuLaunchKernel": &api.launch, "cuGetErrorName": &api.errorName,
	} {
		if *f, err = purego.Dlsym(lib, name); err != nil {
			return fmt.Errorf("the NVIDIA driver has no %s: %w", name, err)
		}
	}
	return check("cuInit", call(api.init, 0))
})

//go:uintptrescapes
func call(f uintptr, args ...uintptr) uintptr {
	r, _, _ := purego.SyscallN(f, args...)
	return r & 0xffffffff
}

func check(what string, code uintptr) error {
	if code == 0 {
		return nil
	}
	name := fmt.Sprint("error ", code)
	var text *byte
	if call(api.errorName, code, uintptr(unsafe.Pointer(&text))) == 0 && text != nil {
		n := 0
		for *(*byte)(unsafe.Add(unsafe.Pointer(text), n)) != 0 {
			n++
		}
		name = string(unsafe.Slice(text, n))
	}
	return fmt.Errorf("%s: %s", what, name)
}

// Device is one card and all that was made on it. Everything but Do must be called inside Do.
type Device struct {
	Name  string
	Units int // streaming multiprocessors

	handle   int32
	context  uintptr
	bufs     map[Buf]bool
	modules  []uintptr
	streams  []uintptr
	events   []Event
	launches int
}

// Buf is memory on a card; 0 is none. Adding to it gives an address further on, in bytes.
type Buf uint64

// Func is a kernel.
type Func struct {
	handle uintptr
	name   string
}

// Event is a point in a stream that another can wait for.
type Event uintptr

func Count() (int, error) {
	if err := bind(); err != nil {
		return 0, err
	}
	var n int32
	err := check("cuDeviceGetCount", call(api.deviceGetCount, uintptr(unsafe.Pointer(&n))))
	return int(n), err
}

func Open(index int) (*Device, error) {
	if err := bind(); err != nil {
		return nil, err
	}
	d := &Device{bufs: map[Buf]bool{}}
	if err := check("cuDeviceGet", call(api.deviceGet, uintptr(unsafe.Pointer(&d.handle)), uintptr(index))); err != nil {
		return nil, err
	}
	var name [100]byte
	if call(api.deviceGetName, uintptr(unsafe.Pointer(&name[0])), uintptr(len(name)-1), uintptr(d.handle)) == 0 {
		n := 0
		for name[n] != 0 {
			n++
		}
		d.Name = string(name[:n])
	}
	const multiprocessors = 16
	var units int32
	if err := check("cuDeviceGetAttribute", call(api.deviceGetAttribute, uintptr(unsafe.Pointer(&units)), multiprocessors, uintptr(d.handle))); err != nil {
		return nil, err
	}
	d.Units = int(units)
	return d, check("cuDevicePrimaryCtxRetain", call(api.contextRetain, uintptr(unsafe.Pointer(&d.context)), uintptr(d.handle)))
}

// Do runs f on a thread that has the device current.
func (d *Device) Do(f func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := check("cuCtxSetCurrent", call(api.contextSetCurrent, d.context)); err != nil {
		return err
	}
	return f()
}

// Close frees everything made on the device.
func (d *Device) Close() error {
	err := d.Do(func() error {
		for _, s := range d.streams {
			call(api.streamSync, s)
			call(api.streamDestroy, s)
		}
		for _, e := range d.events {
			call(api.eventDestroy, uintptr(e))
		}
		for b := range d.bufs {
			call(api.free, uintptr(b))
		}
		for _, m := range d.modules {
			call(api.moduleUnload, m)
		}
		return check("cuCtxSetCurrent", call(api.contextSetCurrent, 0))
	})
	d.streams, d.events, d.bufs, d.modules = nil, nil, nil, nil
	if e := check("cuDevicePrimaryCtxRelease", call(api.contextRelease, uintptr(d.handle))); err == nil {
		err = e
	}
	return err
}

func (d *Device) FreeBytes() (int, error) {
	var free, total uint64
	err := check("cuMemGetInfo", call(api.memInfo, uintptr(unsafe.Pointer(&free)), uintptr(unsafe.Pointer(&total))))
	return int(free), err
}

// Launches is how many kernels have been started.
func (d *Device) Launches() int { return d.launches }

func (d *Device) Alloc(bytes int) (Buf, error) {
	var b Buf
	if err := check(fmt.Sprintf("cuMemAlloc of %d bytes", bytes), call(api.alloc, uintptr(unsafe.Pointer(&b)), uintptr(max(bytes, 4)))); err != nil {
		return 0, err
	}
	d.bufs[b] = true
	return b, nil
}

func (d *Device) Free(b Buf) error {
	if !d.bufs[b] {
		return fmt.Errorf("not an allocation: %#x", uint64(b))
	}
	delete(d.bufs, b)
	return check("cuMemFree", call(api.free, uintptr(b)))
}

type number interface {
	~int8 | ~uint8 | ~int16 | ~uint16 | ~int32 | ~uint32 | ~float32 | ~float64
}

func sizeOf[T number](x []T) uintptr { return uintptr(len(x)) * unsafe.Sizeof(x[0]) }

// Upload copies x to the device and waits. It doesn't wait for what a stream is still doing.
func Upload[T number](b Buf, x []T) error {
	if len(x) == 0 {
		return nil
	}
	return check("cuMemcpyHtoD", call(api.upload, uintptr(b), uintptr(unsafe.Pointer(&x[0])), sizeOf(x)))
}

// Download copies from the device and waits, but not for a stream: Sync it first.
func Download[T number](x []T, b Buf) error {
	if len(x) == 0 {
		return nil
	}
	return check("cuMemcpyDtoH", call(api.download, uintptr(unsafe.Pointer(&x[0])), uintptr(b), sizeOf(x)))
}

// Pin keeps x where it is in the host's memory, so that every card can copy to and from it on its own.
func Pin(x []byte) error {
	const forAll = 1
	return check("cuMemHostRegister", call(api.pin, uintptr(unsafe.Pointer(&x[0])), uintptr(len(x)), forAll))
}

func Unpin(x []byte) error {
	return check("cuMemHostUnregister", call(api.unpin, uintptr(unsafe.Pointer(&x[0]))))
}

// Load gives a module's kernels by name.
func (d *Device) Load(ptx []byte, names ...string) (map[string]Func, error) {
	text := append(append(make([]byte, 0, len(ptx)+1), ptx...), 0)
	var module uintptr
	if err := check("cuModuleLoadData", call(api.moduleLoad, uintptr(unsafe.Pointer(&module)), uintptr(unsafe.Pointer(&text[0])))); err != nil {
		return nil, err
	}
	d.modules = append(d.modules, module)
	all := map[string]Func{}
	for _, name := range names {
		f, z := Func{name: name}, append([]byte(name), 0)
		if err := check("kernel "+name, call(api.moduleGetFunction, uintptr(unsafe.Pointer(&f.handle)), module, uintptr(unsafe.Pointer(&z[0])))); err != nil {
			return nil, err
		}
		all[name] = f
	}
	return all, nil
}

func (d *Device) NewEvent() (Event, error) {
	const noTiming = 2
	var e Event
	if err := check("cuEventCreate", call(api.eventCreate, uintptr(unsafe.Pointer(&e)), noTiming)); err != nil {
		return 0, err
	}
	d.events = append(d.events, e)
	return e, nil
}

const maxArgs = 32

// Stream runs what it is given in order, on its own time. Its first error stays: what follows does nothing, and Sync gives it.
type Stream struct {
	d      *Device
	handle uintptr
	err    error
	values [maxArgs]uint64
	args   [maxArgs]unsafe.Pointer
}

func (d *Device) NewStream() (*Stream, error) {
	s := &Stream{d: d}
	for i := range s.args {
		s.args[i] = unsafe.Pointer(&s.values[i])
	}
	if err := check("cuStreamCreate", call(api.streamCreate, uintptr(unsafe.Pointer(&s.handle)), 0)); err != nil {
		return nil, err
	}
	d.streams = append(d.streams, s.handle)
	return s, nil
}

// Grid is a launch's shape: blocks each way, the threads in one, and the shared memory it asks for in bytes.
type Grid struct{ X, Y, Z, Block, Shared int }

// Over is enough blocks of the given size for n threads.
func Over(n, block int) Grid { return Grid{X: (n + block - 1) / block, Block: block} }

// Launch starts a kernel. An int argument is passed as 32 bits, as the kernels take them.
func (s *Stream) Launch(f Func, g Grid, args ...any) {
	if s.err != nil {
		return
	}
	if len(args) > maxArgs {
		s.err = fmt.Errorf("kernel %s: %d arguments", f.name, len(args))
		return
	}
	for i, a := range args {
		p := unsafe.Pointer(&s.values[i])
		switch a := a.(type) {
		case Buf:
			*(*Buf)(p) = a
		case int:
			*(*int32)(p) = int32(a)
		case float32:
			*(*float32)(p) = a
		case float64:
			*(*float64)(p) = a
		default:
			s.err = fmt.Errorf("kernel %s: argument %d is a %T", f.name, i, a)
			return
		}
	}
	s.d.launches++
	code := call(api.launch, f.handle, uintptr(g.X), uintptr(max(g.Y, 1)), uintptr(max(g.Z, 1)), uintptr(g.Block), 1, 1,
		uintptr(g.Shared), s.handle, uintptr(unsafe.Pointer(&s.args[0])), 0)
	if code != 0 {
		s.err = check(fmt.Sprintf("kernel %s, %+v", f.name, g), code)
	}
}

// Upload copies x in the stream's order. x may be changed once it returns.
func (s *Stream) Upload(b Buf, x []float32) {
	if s.err == nil && len(x) > 0 {
		s.err = check("cuMemcpyHtoDAsync", call(api.uploadAsync, uintptr(b), uintptr(unsafe.Pointer(&x[0])), sizeOf(x), s.handle))
	}
}

// Put copies x to the card in the stream's order. Neither x nor what Fetch writes to may be touched until Sync, and the garbage
// collector mustn't own it.
func (s *Stream) Put(b Buf, x []byte) {
	if s.err == nil && len(x) > 0 {
		s.err = check("cuMemcpyHtoDAsync", call(api.uploadAsync, uintptr(b), uintptr(unsafe.Pointer(&x[0])), uintptr(len(x)), s.handle))
	}
}

// Fetch copies to x from the card.
func (s *Stream) Fetch(x []byte, b Buf) {
	if s.err == nil && len(x) > 0 {
		s.err = check("cuMemcpyDtoHAsync", call(api.downloadAsync, uintptr(unsafe.Pointer(&x[0])), uintptr(b), uintptr(len(x)), s.handle))
	}
}

// Clear zeroes n 32-bit values.
func (s *Stream) Clear(b Buf, n int) {
	if s.err == nil && n > 0 {
		s.err = check("cuMemsetD32Async", call(api.fill, uintptr(b), 0, uintptr(n), s.handle))
	}
}

// Copy copies n 32-bit values from one place on the card to another.
func (s *Stream) Copy(to, from Buf, n int) {
	if s.err == nil && n > 0 {
		s.err = check("cuMemcpyDtoDAsync", call(api.copy, uintptr(to), uintptr(from), uintptr(4*n), s.handle))
	}
}

func (s *Stream) Record(e Event) {
	if s.err == nil {
		s.err = check("cuEventRecord", call(api.eventRecord, uintptr(e), s.handle))
	}
}

func (s *Stream) Wait(e Event) {
	if s.err == nil {
		s.err = check("cuStreamWaitEvent", call(api.streamWaitEvent, s.handle, uintptr(e), 0))
	}
}

// Check makes err the stream's error, if there is one and it is the first.
func (s *Stream) Check(err error) {
	if s.err == nil {
		s.err = err
	}
}

// Err is the first error so far, without waiting for what is still running.
func (s *Stream) Err() error { return s.err }

// Sync waits for everything so far.
func (s *Stream) Sync() error {
	if s.err == nil {
		s.err = check("cuStreamSynchronize", call(api.streamSync, s.handle))
	}
	return s.err
}
