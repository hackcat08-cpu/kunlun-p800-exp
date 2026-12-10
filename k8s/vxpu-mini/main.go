// vxpu-mini: minimal Kunlun XPU vGPU device plugin for HAMi kunlunxin.com/vxpu.
// Serves whole-card devices to kubelet, injects XPU_VISIBLE_DEVICES /
// XPU_CONTAINER_MEMORY_LIMIT into containers based on HAMi scheduler pod
// annotations (hami.io/xpu-devices-allocated), and maintains the HAMi node
// registration annotations (hami.io/node-register-xpu / handshake).
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
)

var (
	resourceName = flag.String("resource-name", "kunlunxin.com/vxpu", "kubelet resource name")
	sockName     = flag.String("sock", "vxpu-mini.sock", "socket file name in device-plugins dir")
	devIdsEnv    = flag.String("device-ids", "", "comma-separated bus ids, e.g. 00000000:43:00.0,...")
	nodeName     = flag.String("node", "", "node name (or env NODE_NAME)")
	memMB        = flag.Int("card-mem", 98304, "per-card memory in MiB")
)

var deviceIDs []string

// slicesPerCard pseudo devices per physical card, matching the driver's
// 32-handle ceiling for 8 cards.
var slicesPerCard = 4

const (
	registerAnno = "hami.io/node-register-xpu"
	handshakeAnno = "hami.io/node-handshake-xpu"
	allocatedAnno = "hami.io/xpu-devices-allocated"
)

type miniPlugin struct {
	v1beta1.UnimplementedDevicePluginServer
	clientset *kubernetes.Clientset
	server    *grpc.Server
	stop      chan interface{}
}

func (p *miniPlugin) GetDevicePluginOptions(ctx context.Context, e *v1beta1.Empty) (*v1beta1.DevicePluginOptions, error) {
	return &v1beta1.DevicePluginOptions{PreStartRequired: false}, nil
}

func (p *miniPlugin) ListAndWatch(e *v1beta1.Empty, s v1beta1.DevicePlugin_ListAndWatchServer) error {
	devs := []*v1beta1.Device{}
	for _, id := range sliceIDs() {
		devs = append(devs, &v1beta1.Device{ID: id, Health: v1beta1.Healthy})
	}
	log.Printf("ListAndWatch: serving %d slice devices", len(devs))
	s.Send(&v1beta1.ListAndWatchResponse{Devices: devs})
	<-p.stop
	return nil
}

// sliceIDs expands each physical card into slicesPerCard pseudo devices so
// kubelet accounting does not cap concurrency at one pod per physical card.
func sliceIDs() []string {
	out := []string{}
	for _, id := range deviceIDs {
		for s := 0; s < slicesPerCard; s++ {
			out = append(out, fmt.Sprintf("%s#%d", id, s))
		}
	}
	return out
}

// findAllocPod returns the HAMi allocated annotation of the pod that is being
// started for the given requested device ids. Kubelet passes no pod identity,
// so we match pods by annotation, preferring an exact bus-id set match with
// the requested cards and pods that are not fully Running yet.
func (p *miniPlugin) findAllocPod(reqIDs []string) (string, bool) {
	if p.clientset == nil {
		return "", false
	}
	reqBuses := map[string]bool{}
	for _, r := range reqIDs {
		reqBuses[strings.Split(r, "#")[0]] = true
	}
	pods, err := p.clientset.CoreV1().Pods("").List(context.TODO(), metav1.ListOptions{FieldSelector: "spec.nodeName=" + *nodeName})
	if err != nil {
		log.Printf("list pods err: %v", err)
		return "", false
	}
	var exact, any *v1.Pod
	for i := range pods.Items {
		pod := &pods.Items[i]
		anno := pod.Annotations[allocatedAnno]
		if anno == "" {
			continue
		}
		if exact == nil || (pod.Status.Phase != v1.PodRunning && exact.Status.Phase == v1.PodRunning) {
			if exact == nil {
				exact = pod
			}
		}
		buses, _ := parseAlloc(anno)
		match := len(buses) > 0
		for _, b := range buses {
			if !reqBuses[b] {
				match = false
				break
			}
		}
		if match && pod.Status.Phase != v1.PodRunning {
			exact = pod
			break
		}
		if any == nil {
			any = pod
		}
	}
	if exact != nil {
		return exact.Annotations[allocatedAnno], true
	}
	if any != nil {
		return any.Annotations[allocatedAnno], true
	}
	return "", false
}

// annotation format per HAMi: "UUID,Type,Usedmem,Usedcores;UUID,Type,Usedmem,Usedcores"
func parseAlloc(anno string) (busIDs []string, totalMem int32) {
	for _, item := range strings.Split(anno, ";") {
		f := strings.Split(item, ",")
		if len(f) < 4 {
			continue
		}
		busIDs = append(busIDs, f[0])
		if m, err := strconv.ParseInt(strings.TrimSpace(f[2]), 10, 32); err == nil {
			totalMem += int32(m)
		}
	}
	return
}

func (p *miniPlugin) Allocate(ctx context.Context, reqs *v1beta1.AllocateRequest) (*v1beta1.AllocateResponse, error) {
	resp := &v1beta1.AllocateResponse{}
	for _, cr := range reqs.ContainerRequests {
		cresp := &v1beta1.ContainerAllocateResponse{}
		envs := map[string]string{}
		if anno, ok := p.findAllocPod(cr.DevicesIds); ok {
			busIDs, totalMem := parseAlloc(anno)
			if len(busIDs) > 0 {
				buses := dedupe(busIDs)
				envs["XPU_VISIBLE_DEVICES"] = strings.Join(buses, ",")
				envs["XPU_CONTAINER_MEMORY_LIMIT"] = strconv.FormatInt(int64(totalMem), 10)
				envs["XPU_MEM_LIMIT_INBYTES"] = strconv.FormatInt(int64(totalMem)*1024*1024, 10)
				envs["BAIDU_COM_DEVICE_IDX"] = busIdxList(buses)
				envs["BAIDU_COM_DEVICE_COUNT"] = strconv.Itoa(len(buses))
				// map the chosen physical cards' device nodes into the container
				for _, b := range buses {
					for i, d := range deviceIDs {
						if d == b {
							cresp.Devices = append(cresp.Devices, &v1beta1.DeviceSpec{
								HostPath:      fmt.Sprintf("/dev/xpu%d", i),
								ContainerPath: fmt.Sprintf("/dev/xpu%d", i),
								Permissions:   "rwm",
							})
						}
					}
				}
				cresp.Devices = append(cresp.Devices, &v1beta1.DeviceSpec{
					HostPath: "/dev/xpuctrl", ContainerPath: "/dev/xpuctrl", Permissions: "rwm",
				})
				log.Printf("Allocate devices=%v mem=%dMiB (from scheduler annotation)", buses, totalMem)
			}
		}
		if envs["XPU_VISIBLE_DEVICES"] == "" {
			buses := []string{}
			for _, d := range cr.DevicesIds {
				buses = append(buses, strings.Split(d, "#")[0])
			}
			buses = dedupe(buses)
			envs["XPU_VISIBLE_DEVICES"] = strings.Join(buses, ",")
			envs["BAIDU_COM_DEVICE_COUNT"] = strconv.Itoa(len(buses))
			log.Printf("Allocate devices=%v (kubelet fallback, no mem limit)", buses)
		}
		cresp.Envs = envs
		resp.ContainerResponses = append(resp.ContainerResponses, cresp)
	}
	return resp, nil
}

func dedupe(in []string) []string {
	seen := map[string]bool{}
	out := []string{}
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func busIdxList(busIDs []string) string {
	idx := []string{}
	for _, b := range busIDs {
		for i, d := range deviceIDs {
			if d == b {
				idx = append(idx, strconv.Itoa(i))
			}
		}
	}
	return strings.Join(idx, ",")
}

func (p *miniPlugin) GetPreferredAllocation(ctx context.Context, req *v1beta1.PreferredAllocationRequest) (*v1beta1.PreferredAllocationResponse, error) {
	resp := &v1beta1.PreferredAllocationResponse{}
	for _, cr := range req.ContainerRequests {
		n := int(cr.AllocationSize)
		if n > len(cr.AvailableDeviceIDs) {
			n = len(cr.AvailableDeviceIDs)
		}
		resp.ContainerResponses = append(resp.ContainerResponses, &v1beta1.ContainerPreferredAllocationResponse{
			DeviceIDs: cr.AvailableDeviceIDs[:n],
		})
	}
	return resp, nil
}

func min(a, b int) int { if a < b { return a }; return b }

func (p *miniPlugin) PreStartContainer(ctx context.Context, r *v1beta1.PreStartContainerRequest) (*v1beta1.PreStartContainerResponse, error) {
	return &v1beta1.PreStartContainerResponse{}, nil
}

func (p *miniPlugin) cleanup() { close(p.stop); if p.server != nil { p.server.Stop() }; os.Remove(filepath.Join(v1beta1.DevicePluginPath, *sockName)) }

func (p *miniPlugin) serve() {
	sock := filepath.Join(v1beta1.DevicePluginPath, *sockName)
	os.Remove(sock)
	lis, err := net.Listen("unix", sock)
	if err != nil {
		log.Fatalf("listen %s: %v", sock, err)
	}
	p.server = grpc.NewServer([]grpc.ServerOption{}...)
	v1beta1.RegisterDevicePluginServer(p.server, p)
	log.Printf("serving %s on %s", *resourceName, sock)
	go func() {
		if err := p.server.Serve(lis); err != nil {
			log.Fatalf("serve: %v", err)
		}
	}()
	conn, err := grpc.NewClient("unix://"+v1beta1.KubeletSocket, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		log.Fatalf("dial kubelet: %v", err)
	}
	defer conn.Close()
	c := v1beta1.NewRegistrationClient(conn)
	_, err = c.Register(context.TODO(), &v1beta1.RegisterRequest{
		Version:            v1beta1.Version,
		Endpoint:           *sockName,
		ResourceName:       *resourceName,
		Options:            &v1beta1.DevicePluginOptions{PreStartRequired: false},
	})
	if err != nil {
		log.Fatalf("register with kubelet: %v", err)
	}
	log.Printf("registered %s with kubelet", *resourceName)
}

// maintainHAMiAnnotations keeps the node register-xpu annotation and the
// handshake heartbeat fresh so the HAMi scheduler sees a healthy device node.
func (p *miniPlugin) maintainHAMiAnnotations() {
	type devInfo struct {
		ID      string `json:"id"`
		Index   int    `json:"index"`
		Count   int32  `json:"count"`
		Devmem  int32  `json:"devmem"`
		Devcore int32  `json:"devcore"`
		Type    string `json:"type"`
		Numa    int    `json:"numa"`
		Health  bool   `json:"health"`
		Mode    string `json:"mode"`
	}
	n := len(deviceIDs)
	list := []devInfo{}
	for i, id := range deviceIDs {
		numa := 0
		if i >= n/2 {
			numa = 1
		}
		list = append(list, devInfo{ID: id, Index: i, Count: 100, Devmem: int32(*memMB), Devcore: 100, Type: "XPU", Numa: numa, Health: true, Mode: ""})
	}
	reg, _ := json.Marshal(list)
	for {
		if p.clientset != nil {
			node, err := p.clientset.CoreV1().Nodes().Get(context.TODO(), *nodeName, metav1.GetOptions{})
			if err != nil {
				log.Printf("get node err: %v", err)
			} else {
				ts := time.Now().Format("2006-01-02 15:04:05")
				node.Annotations[registerAnno] = string(reg)
				node.Annotations[handshakeAnno] = "Reported_" + ts
				if _, err := p.clientset.CoreV1().Nodes().Update(context.TODO(), node, metav1.UpdateOptions{}); err != nil {
					log.Printf("update node annotations err: %v", err)
				}
			}
		}
		time.Sleep(30 * time.Second)
	}
}

func discoverDevices() []string {
	if v := os.Getenv("XPU_DEVICE_IDS"); v != "" {
		return strings.Split(v, ",")
	}
	if *devIdsEnv != "" {
		return strings.Split(*devIdsEnv, ",")
	}
	// scan /dev/xpu[0-9]+ and map to PCI bus ids via sysfs
	ids := []string{}
	re := regexp.MustCompile(`/dev/xpu(\d+)$`)
	matches, _ := filepath.Glob("/dev/xpu[0-9]*")
	for _, m := range matches {
		mm := re.FindStringSubmatch(m)
		if mm == nil {
			continue
		}
		idx := mm[1]
		link, err := os.Readlink(filepath.Join("/sys/class/xpu/xpu"+idx, "device"))
		if err != nil {
			// fall back to index-based pseudo id
			ids = append(ids, fmt.Sprintf("00000000:%02s:00.0", idx))
			continue
		}
		bus := strings.TrimPrefix(filepath.Base(link), "0000:")
		ids = append(ids, "0000:"+bus)
	}
	return ids
}

func main() {
	flag.Parse()
	if *nodeName == "" {
		*nodeName = os.Getenv("NODE_NAME")
	}
	if *nodeName == "" {
		log.Fatal("node name required (-node or NODE_NAME)")
	}
	deviceIDs = discoverDevices()
	if len(deviceIDs) == 0 {
		log.Fatal("no XPU devices discovered (set XPU_DEVICE_IDS env)")
	}
	log.Printf("vxpu-mini node=%s resource=%s devices=%v", *nodeName, *resourceName, deviceIDs)

	var clientset *kubernetes.Clientset
	if cfg, err := rest.InClusterConfig(); err == nil {
		if cs, err := kubernetes.NewForConfig(cfg); err == nil {
			clientset = cs
		}
	} else {
		log.Printf("no in-cluster config: %v (annotation/env injection disabled)", err)
	}

	_ = unix.Umask(0)
	p := &miniPlugin{clientset: clientset, stop: make(chan interface{})}
	sig := make(chan os.Signal, 1)
	// graceful stop on SIGTERM
	go func() {
		<-sig
		p.cleanup()
		os.Exit(0)
	}()
	p.serve()
	go p.maintainHAMiAnnotations()
	select {} // block forever
}
