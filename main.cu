#include "view.hpp"
#include <deque>
int main(int argc,char** argv)try{
 std::ios::sync_with_stdio(false);
 auto arg=[&](const std::string& flag,const char* other=nullptr)->std::string{
  for(int i=1;i+1<argc;i++)if(argv[i]==flag)return argv[i+1];
  if(other)return other;throw std::runtime_error("Missing "+flag);
 };
 // The desktop, the app and the browser keep running while the model works.
 SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
 cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync|cudaDeviceMapHost);
 const int ctx=std::max(8192,std::min(1048576,std::stoi(arg("--max-context","262144"))));
 const size_t reserve=size_t(std::max(512,std::stoi(arg("--vram-reserve-mib","768"))))<<20;
 const size_t ram=size_t(std::max(512,std::stoi(arg("--ram-reserve-mib","2560"))))<<20;
 // DMTP: by hand with --dmtp, or as the app's Drafting switch says, which comes in the environment
 auto env=[](const char* n,const char* other){const char* v=getenv(n);return std::string(v&&*v?v:other);};
 std::string dmtp=arg("--dmtp","");if(dmtp.empty()&&env("STRATA_DMTP","0")=="1")dmtp=env("STRATA_DMTP_MODEL","");
 if(!dmtp.empty()&&GetFileAttributesA(dmtp.c_str())==INVALID_FILE_ATTRIBUTES){std::cerr<<"DMTP stays off, its file is missing: "<<dmtp<<std::endl;dmtp.clear();}
 hyper::Engine engine(arg("--native"),arg("--ple-gguf"),arg("--expert-profile"),ctx,reserve,ram,arg("--mtp",""),std::stoi(arg("--spec","3"))-1,dmtp);engine.flashSure=std::stof(arg("--dmtp-sure",env("STRATA_DMTP_CONF","0.5").c_str()));engine.flashMost=std::max(1,std::min(hyper::W-1,std::stoi(env("STRATA_DMTP_SPEC","8"))-1));engine.minChance=std::stof(arg("--spec-min-p","0"));engine.copies=std::stoi(arg("--copy-draft","7"));
 for(int i=1;i<argc;i++)if(!strcmp(argv[i],"--experimental"))engine.experimental=true;
 std::cerr<<"Experimental optimizations: "<<(engine.experimental?"on":"off")<<std::endl;
 // kept on the drive only where the app says so
 for(int i=1;i<argc;i++)if(std::string(argv[i])=="--conversation-spill-persist"&&arg("--conversation-spill-dir","")!="")engine.openStore(arg("--conversation-spill-dir"),hyper::u64(std::max(0,std::stoi(arg("--conversation-spill-mib","12288"))))<<20);
 const double quietFor=getenv("HYPER_SAVE_NOW")?1:0;auto asked=hyper::Clock::now();
 hyper::View view;view.open(engine);
 std::mutex guard;std::condition_variable wake;std::deque<std::string> requests;
 std::thread reader([&]{
  std::string line;
  while(std::getline(std::cin,line)){
   if(line=="QUIT")break;
   if(line=="STOP"){hyper::cancel=true;continue;}
   std::lock_guard<std::mutex> lock(guard);requests.push_back(std::move(line));wake.notify_one();
  }
  hyper::cancel=true;std::lock_guard<std::mutex> lock(guard);requests.push_back("QUIT");wake.notify_one();
 });
 std::cout<<"READY "<<engine.ctx<<" stop"<<std::endl;
 for(;;){
  std::unique_lock<std::mutex> lock(guard);
  // an idle engine still hands VRAM to whoever needs it
  while(!wake.wait_for(lock,std::chrono::milliseconds(250),[&]{return !requests.empty();})){lock.unlock();try{engine.balance();engine.keepChats(hyper::ms(asked)+quietFor*1e9);}catch(std::exception& e){std::cerr<<"balance: "<<e.what()<<std::endl;}lock.lock();}
  auto line=std::move(requests.front());requests.pop_front();if(line!="QUIT")hyper::cancel=false;lock.unlock();
  if(line=="QUIT")break;
  try{
   char* p=line.data();
   const bool seeing=!strncmp(p,"GENI ",5);if(!seeing&&strncmp(p,"GEN ",4))throw std::runtime_error("Only GEN and GENI are known");
   p+=seeing?5:4;int limit=int(strtol(p,&p,10));if(limit<1)throw std::runtime_error("Bad token limit");
   std::string file;if(seeing){while(*p==' ')p++;while(*p&&*p!=' ')file+=*p++;}
   std::vector<int> ids;ids.reserve(line.size()/5);
   for(;;){
    while(*p==' '||*p=='\r')p++;if(!*p)break;
    if(*p<'0'||*p>'9')throw std::runtime_error("Bad token");
    long id=strtol(p,&p,10);if(id<0||id>=hyper::vocab)throw std::runtime_error("Bad token");ids.push_back(int(id));
   }
   const int count=int(ids.size());hyper::Pictures look;if(seeing)look.read(file,ids);else if(std::find(ids.begin(),ids.end(),hyper::PicToken)!=ids.end())throw std::runtime_error("The text has a place for a picture but none came with it");
   if(!count||count>=engine.ctx)throw std::runtime_error("The conversation has "+std::to_string(count)+" tokens, the context holds "+std::to_string(engine.ctx));
   limit=std::min(limit,engine.ctx-count);
   auto began=hyper::Clock::now();int n=0,reused=0;double pp=0,dec=0;long long drafted=0,right=0;const char* reason="length";
   try{
    reused=engine.resume(ids);std::cout<<"RESUME "<<reused<<std::endl;
    int out=engine.prompt(ids,[&](int at){double t=hyper::ms(began);std::cout<<"PP "<<at<<' '<<count<<' '<<int(t)<<' '<<(at-reused)*1000./t<<std::endl;},look.pics,look.rows.data());
    pp=hyper::ms(began);auto first=hyper::Clock::now();
    std::vector<int> got{out};const auto offered=engine.offered,accepted=engine.accepted;
    for(bool more=true;more;){
     for(int t:got){std::cout<<"T "<<t<<'\n';++n;if(t==248046||t==248044){reason="stop";more=false;break;}if(n>=limit){more=false;break;}}
     std::cout.flush();if(!more)break;
     if(hyper::cancel){reason="cancel";break;}
     engine.step(got.back(),limit-n,got);
    }
    drafted=engine.offered-offered;right=engine.accepted-accepted;
    dec=hyper::ms(first);engine.mark();
   }catch(hyper::Cancelled&){reason="cancel";if(!pp)pp=hyper::ms(began);}
   std::cout<<"DONE "<<n<<' '<<count<<' '<<pp<<' '<<dec<<' '<<reason<<' '<<right<<' '<<drafted<<' '<<reused<<" 0 0 0 0 0 0 "<<count-reused<<std::endl;
  }catch(std::exception& e){std::cerr<<"request failed: "<<e.what()<<std::endl;std::cout<<"ERR "<<e.what()<<std::endl;}
  asked=hyper::Clock::now();
 }
 try{engine.saveAll();}catch(std::exception& e){std::cerr<<"saving: "<<e.what()<<std::endl;}
 engine.report();if(getenv("HYPER_VERIFY"))engine.verify();std::cout.flush();std::cerr.flush();
 // the driver frees everything with the process; joining a reader blocked on stdin could hang
 ExitProcess(0);
}catch(std::exception& e){std::cerr<<e.what()<<std::endl;ExitProcess(1);}
