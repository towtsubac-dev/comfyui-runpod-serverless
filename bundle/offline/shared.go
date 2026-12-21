// Keep the base runtime and common encoder/VAEs from the pinned 3+1+4+1+1 bundle.
package main

import (
    "fmt"
    "os"
    "github.com/google/go-containerregistry/pkg/authn"
    "github.com/google/go-containerregistry/pkg/name"
    v1 "github.com/google/go-containerregistry/pkg/v1"
    "github.com/google/go-containerregistry/pkg/v1/mutate"
    "github.com/google/go-containerregistry/pkg/v1/remote"
)

func must[T any](v T, err error) T {
    if err != nil { panic(err) }
    return v
}
func main() {
    auth := remote.WithAuthFromKeychain(authn.DefaultKeychain)
    repo := "ghcr.io/towtsubac-dev/tela-h3"
    get := func(tag string) v1.Image {
        return must(remote.Image(must(name.ParseReference(repo+":"+tag)),auth,
            remote.WithPlatform(v1.Platform{OS:"linux",Architecture:"amd64"})))
    }
    base := get("91c1b0ee48cce33b4c50428c98da9f9b241477c0")
    layers := must(get("models-37ca94e8de144e000cede8482edbcfc81e6706c1").Layers())
    original := must(base.Layers())
    if len(layers)!=len(original)+10 { panic("unexpected bundle layout") }
    for i,l := range original {
        if must(l.Digest())!=must(layers[i].Digest()) { panic("runtime mismatch") }
    }
    var saved int64
    for _,l := range layers[len(original):len(original)+4] { saved+=must(l.Size()) }
    shared := must(mutate.AppendLayers(base,layers[len(original)+4:]...))
    tag := must(name.NewTag(repo+":shared-"+os.Getenv("GITHUB_SHA")))
    if err:=remote.Write(tag,shared,auth);err!=nil {panic(err)}
    fmt.Println("Removed compressed bytes",saved)
}
