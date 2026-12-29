#include "model.hpp"
int main(int argc,char** argv)try{
 for(int i=1;i<argc;i++){
  hyper::GG f(argv[i]);std::cout<<argv[i]<<" "<<f.weights.size()<<" tensors\n";
  for(auto& [k,v]:f.arrays){std::cout<<k;for(auto n:v)std::cout<<" "<<n;std::cout<<"\n";}
  for(auto& [k,t]:f.weights)std::cout<<k<<" "<<t.type<<" "<<t.x<<" "<<t.y<<" "<<t.z<<" "<<t.span<<"\n";
 }
}catch(std::exception& e){std::cerr<<e.what();return 1;}
