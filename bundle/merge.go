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

func must[T any](v T, err error) T { if err!=nil { panic(err) }; return v }
func main(){
 auth:=remote.WithAuthFromKeychain(authn.DefaultKeychain)
 get:=func(ref string) v1.Image {
  return must(remote.Image(must(name.ParseReference(ref)),auth,remote.WithPlatform(v1.Platform{OS:"linux",Architecture:"amd64"})))
 }
 base:=os.Getenv("BASE")
 image:=get(base)
 original:=must(image.Layers())
 repo:=must(name.ParseReference(base)).Context().Name()
 sha:=os.Getenv("GITHUB_SHA")
 for i,n:=range []int{3,1,4,1,1}{
  layers:=must(get(fmt.Sprintf("%s:weights-%s-%d",repo,sha,i)).Layers())
  if len(layers)!=len(original)+n {panic("layer count")}
  for j,l:=range original {if must(l.Digest())!=must(layers[j].Digest()){panic("base mismatch")}}
  image=must(mutate.AppendLayers(image,layers[len(original):]...))
 }
 tag:=must(name.NewTag(repo+":models-"+sha))
 if err:=remote.Write(tag,image,auth);err!=nil{panic(err)}
 fmt.Println(tag,must(image.Digest()))
}
