package main

import (
	"context"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
)

const (
	endpoint = "tianniu-deepseek-xpu-quad.sock"
	resource = "tianniu.local/deepseek-xpu-quad"
	deviceID = "p800-0-1-2-3"
)

type devicePlugin struct {
	pluginapi.UnimplementedDevicePluginServer
}

func (*devicePlugin) GetDevicePluginOptions(context.Context, *pluginapi.Empty) (*pluginapi.DevicePluginOptions, error) {
	return &pluginapi.DevicePluginOptions{}, nil
}

func (*devicePlugin) ListAndWatch(_ *pluginapi.Empty, stream pluginapi.DevicePlugin_ListAndWatchServer) error {
	if err := stream.Send(&pluginapi.ListAndWatchResponse{
		Devices: []*pluginapi.Device{{ID: deviceID, Health: pluginapi.Healthy}},
	}); err != nil {
		return err
	}
	<-stream.Context().Done()
	return stream.Context().Err()
}

func (*devicePlugin) Allocate(_ context.Context, request *pluginapi.AllocateRequest) (*pluginapi.AllocateResponse, error) {
	response := &pluginapi.AllocateResponse{}
	for _, container := range request.ContainerRequests {
		if len(container.DevicesIDs) != 1 || container.DevicesIDs[0] != deviceID {
			return nil, fmt.Errorf("invalid allocation request")
		}
		response.ContainerResponses = append(response.ContainerResponses, &pluginapi.ContainerAllocateResponse{
			Devices: []*pluginapi.DeviceSpec{
				{HostPath: "/dev/xpu0", ContainerPath: "/dev/xpu0", Permissions: "rwm"},
				{HostPath: "/dev/xpu1", ContainerPath: "/dev/xpu1", Permissions: "rwm"},
				{HostPath: "/dev/xpu2", ContainerPath: "/dev/xpu2", Permissions: "rwm"},
				{HostPath: "/dev/xpu3", ContainerPath: "/dev/xpu3", Permissions: "rwm"},
				{HostPath: "/dev/xpuctrl", ContainerPath: "/dev/xpuctrl", Permissions: "rwm"},
			},
		})
	}
	return response, nil
}

func main() {
	socketPath := filepath.Join(pluginapi.DevicePluginPath, endpoint)
	if err := os.Remove(socketPath); err != nil && !os.IsNotExist(err) {
		log.Fatal(err)
	}
	listener, err := net.Listen("unix", socketPath)
	if err != nil {
		log.Fatal(err)
	}

	server := grpc.NewServer()
	pluginapi.RegisterDevicePluginServer(server, &devicePlugin{})
	go func() {
		if err := server.Serve(listener); err != nil {
			log.Fatal(err)
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
	connection, err := grpc.DialContext(ctx, "unix://"+pluginapi.KubeletSocket,
		grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithBlock())
	if err != nil {
		cancel()
		log.Fatal(err)
	}
	_, err = pluginapi.NewRegistrationClient(connection).Register(ctx, &pluginapi.RegisterRequest{
		Version: pluginapi.Version, Endpoint: endpoint, ResourceName: resource,
	})
	cancel()
	connection.Close()
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("registered %s for XPU cards 0 through 3", resource)

	for range time.Tick(5 * time.Second) {
		if _, err := os.Stat(socketPath); err != nil {
			log.Fatal("device socket lost: ", err)
		}
	}
}
