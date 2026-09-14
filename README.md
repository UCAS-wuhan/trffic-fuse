# TrafficFuse

TrafficFuse 主分支是自行编写的交通雷视融合库。其他分支为其他论文试验。

## 克隆分支

基于 new_branch_base 分支进行克隆，

克隆指定分支到本地指令：
```
git clone --single-branch -b dev https://github.com/用户名/仓库名.git /Users/me/projects/myproject
```
说明：
-b <分支名>：指定要检出的分支。
--single-branch：只克隆指定分支。
最后的路径就是本地指定文件夹。
如果该文件夹已经存在且不为空，git clone 会报错。
