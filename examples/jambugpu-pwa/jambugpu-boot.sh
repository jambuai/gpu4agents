#!/system/bin/sh
# Magisk late_start service script: levanta o painel jambuGPU dentro do
# chroot Kali automaticamente a cada boot do Android.
# Instalado em /data/adb/service.d/jambugpu.sh

C=/data/local/nhsystem/kali-arm64
LOG=/data/local/tmp/jambugpu-boot.log

echo "$(date) boot: aguardando storage" >> "$LOG"
sleep 15

# binds necessarios para o chroot funcionar (nao sobrevivem ao reboot)
#
# IMPORTANTE: /dev no Android e um mount "shared" (propagacao de mount).
# Um bind simples herda essa propagacao, entao qualquer mudanca de mount
# feita depois em QUALQUER lado (host ou chroot) - incluindo o Android
# remontando /dev/binderfs mais tarde no boot, ou nos remontando algo
# dentro do chroot - se propaga pro outro lado e duplica/corrompe o
# /dev/binderfs real, quebrando o Binder do sistema inteiro (nenhum app
# novo abre). Ja aconteceu duas vezes. --make-private corta essa
# propagacao nos dois sentidos assim que o bind e feito.
if ! mountpoint -q "$C/dev"; then
  mount -o bind /dev "$C/dev"
  mount --make-private "$C/dev"
fi
# o chroot nunca precisa do binder do Android - garantir que nao sobrou
# visivel por aqui, idempotente mesmo que ja tenha sido desmontado antes.
umount -l "$C/dev/binderfs" 2>/dev/null
mountpoint -q "$C/sys" || mount -o bind /sys "$C/sys"
mountpoint -q "$C/proc" || mount -o bind /proc "$C/proc"
# devpts proprio: sem isso tmux (e qualquer coisa que aloque pty, como o
# terminal web do Claude Code) falha com "fork failed: No such device".
mountpoint -q "$C/dev/pts" || mount -t devpts devpts "$C/dev/pts" -o rw,noexec,nosuid,gid=5,mode=620,ptmxmode=666

# SHELL=/system/bin/sh vaza do Android pro chroot (nao existe ai dentro) e
# faz qualquer coisa que abra um pty com base nessa variavel (tmux, script)
# morrer na hora, sem erro visivel. SHELL=/bin/bash aqui garante que tudo
# que este script e os processos que ele sobe herdem um shell valido.
ENV="chroot $C /usr/bin/env PATH=/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root SHELL=/bin/bash"

mkdir -p "$C/root/engagements/redmi-lab/.jambugpu"

# so sobe se nao estiver rodando ainda (idempotente em reinicios do script)
if ! $ENV pgrep -f "[s]erver.py" > /dev/null 2>&1; then
  echo "$(date) boot: subindo jambuGPU" >> "$LOG"
  $ENV sh -c "cd /root/engagements/redmi-lab/jambugpu && nohup python3 server.py >> /root/engagements/redmi-lab/.jambugpu/server.log 2>&1 &"
else
  echo "$(date) boot: jambuGPU ja rodando" >> "$LOG"
fi

# watchdog do gateway (gpu gateway, porta 18090): `gpu gateway install` so
# escreve um unit de systemd, e esse chroot nao tem systemd de verdade rodando
# (PID 1 e o init do Android) - sem isso, se o gateway cair, a sessao do
# Claude Code fica sem backend e ninguem percebe ate tentar usar de novo.
if ! $ENV pgrep -f "[g]ateway-watchdog.sh" > /dev/null 2>&1; then
  echo "$(date) boot: subindo gateway-watchdog" >> "$LOG"
  $ENV sh -c "nohup bash /root/engagements/redmi-lab/jambugpu/gateway-watchdog.sh >> /root/engagements/redmi-lab/.jambugpu/gateway-watchdog.log 2>&1 &"
else
  echo "$(date) boot: gateway-watchdog ja rodando" >> "$LOG"
fi
