"""Phase 16 Track 1: Deep 3-Feature (M_1, M_2, S) Classical-BV H_2 <= 30,582 (k = 3,404) Certifier.

Pushes the unconditional classical Bombieri-Vinogradov (theta < 1/2, Polymath8b Theorem 26(i),
threshold M_{k,eps} > 8) upper bound on H_2 = liminf (p_{n+2} - p_n) strictly below the Phase 15
record H_2 <= 30,606 (k = 3,406) down to:

  - **k = 3,404, H_2 <= 30,582** (-24 vs Phase 15's 30,606, -46 vs Phase 13's 30,628,
    -52 vs the 30,634 benchmark):
    - Narrowest contiguous 3,404-subtuple of `results/classical-bv-30634/tuple-3409.txt`
      (slice `[5:3409]`, deterministically verified admissible with 0 blocking primes <= 3,404).
    - Deep 3-feature (max t_i, 2nd-max t_i, sum t_i) witness with re-optimized 3D ridge
      (offset d = 6, A = 27,709 = round(8.14 * 3404), eps = 9/2048), tightened support
      (b in [0.035, 0.48], r in [0.65, 1 + 9/2048]), M = 22 boxes (P = 253 order-statistic
      pairs), and N_R = 119 radii.
    - Live 100% outward-rounded `mpmath.iv` (dps = 40) certification:
        * h = 1/16384, modes = 640: M_{3404, 9/2048} >= 8.00009960287230015 > 8
        * h = 1/16384, modes = 768: M_{3404, 9/2048} >= 8.00010928976424118 > 8
        * h = 1/32768, modes = 768: M_{3404, 9/2048} >= 8.0001581878403929  > 8

Also documents the honest continuum floor of the pure 3-feature (M_1, M_2, S) rational-g(t)
family: scaling to M = 24..28 boxes (P = 300..406 pairs) at k = 3,403 (diameter 30,574) saturates
at M_{3403, 9/2048} >= 7.99992561329382834 < 8 (h = 1/32768, modes = 768), showing k = 3,404
is the exact sharp floor of this ansatz under classical BV.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hl1_harness.h2_3407_pusher import (
    Phase15H2RecordResult,
    ThreeFeatureCertResult,
    ThreeFeatureWitness,
    _certify_record_spec,
    build_3feat_witness_from_scratch,
    certify_3feat_enlarged_simplex,
    load_embedded_3feat_witness,
)
from hl1_harness.h2_kaioken_pusher import DEFAULT_BV_3409_TUPLE_PATH


# ---------------------------------------------------------------------------
# Phase 16 Track 1 Deep 3-Feature Witness Specification (k = 3,404, H_2 <= 30,582)
# ---------------------------------------------------------------------------

H2_BV_30582_K3404_DEEP_SPEC: dict[str, Any] = {
    "label": "H_2_BV_30582_k3404_3feat_deep",
    "regime": "Classical Bombieri-Vinogradov (theta < 1/2)",
    "m": 3,
    "threshold": 8.0,
    "k": 3404,
    "A": 27709,  # round(8.14 * 3404)
    "offset": 6,
    "period": 10,
    "inv_h": 16384,  # fft_size = 163,840
    "modes": 640,
    "tilt": "6",
    "eps_num": 9,
    "eps_den": 2048,
    "snap_den": 4096,
    "b_min": 0.035,
    "b_max": 0.48,
    "n_boxes": 22,  # P = 253 order-statistic pairs
    "r_min": 0.65,
    "r_mid": 0.96,
    "n_r1": 82,
    "n_r2": 22,
    "n_r3": 16,
    "height_scale": 10_000,
    "dps": 40,
    "diameter": 30582,
    "subtuple_start_index": 5,
    "baseline_phase15_diameter": 30606,
    "baseline_phase13_diameter": 30628,
    "baseline_30634_diameter": 30634,
    "verified_highres_inv_h_32768_modes_768_lower": 8.0001581878403929,
}

# Honest empirical continuum-floor probe at k = 3,403 (diam 30,574): does NOT cross 8.0.
H2_BV_30574_K3403_FLOOR_PROBE: dict[str, Any] = {
    "k": 3403,
    "diameter": 30574,
    "subtuple_start_index": 6,
    "best_m24_nr129_inv_h_32768_modes_768_iv_lower": 7.99992561329382834,
    "best_m28_nr149_inv_h_32768_modes_640_iv_lower": 7.99989105146376822,
    "certified": False,
    "note": "Pure 3-feature (M_1, M_2, S) rational-g(t) continuum floor reached between k=3,404 and k=3,403.",
}

_HEIGHTS_K3404_M22_B85: str = (
    "c-oA+1DK>~x29VeA0py&e6}JotFmm{wryKowr$(CZD-lGZP%=>GiUF8=IohkDzE?V?rP=Awch8s@2cu|Ms+*R8Rw|(T-"
    "Wwyc%nbl|K!(?9*M?cePWkl@$v2Ax5R&pPm|CvVQj+Ygv$wU65^6m$+_fo^0?%05-ufdNEnt-"
    "Ex}B<5kDb5U;N|PkeCr$70nXe<fro&dX(4BJ?o@$df7>qX4Nw17`JsvFQ*Mrw<ynLOD-Yx6xRqhc#ba`>Bg;RUo$C~mh^h+6"
    "IqCyOgs)32+t2C58VjP4Au^6!JGJ8yb+!Pe~oRzdSV4J96OCpMeCs{(6`7|q!*GKSrVuah!3EFXK`2J_Q$P>n-"
    "w=Qu5VoXxCU{R<BG*iGa6WLtd{nDyQXu>$>XkdEpLqX$7|*v^W&raq8FlGtW9iv>`g3XeBJnw@tfi=#lMM16ZixbJ|YQ$gqQ"
    "JW;#bD^i7yo&iBF0Rie-vji}r|$(S<PWW-"
    "q<B$d%oJ&Lg|1z0mq>mN2Kmya{?MZK?W1iC1dLQ>3#ZD&`fs@v9<FxfoZ6oz2{#ZMq4yj{HiLAm)ax@Tt(yP@&NG;I?4bV3y"
    "z~d^6q^&yIh`wqo6}+}Iy<KROUCj0Vu12!pH+^axZ9WDEEKBJeTpZd_8_UYL4L+}OB&aife^W=re3Rm|REyUuXuqf^^G<>v7"
    "gdzjzA-|4f_y3rNUH_`Mk^Mcs<*sque8>|-JJicRm*Z5BHE#j-"
    "k=a2W|zr{|)rp0Q;lvonX>PHXywfxs!Pw$W0%l+cCcCOe3?WGoC)i<{pA)|)AOna?nQ~M};WkfD24HS<EA)yFAJd(sQTorZ>"
    "^MFoI_oI?XpX^C|53dL}4!hy2p-"
    "G{NAvTm092G1X3<r<l1MmWPGJFr#3(J9hL|3DA(8)+V@*=Q5FgGwX&^k~lkSCBLpayW5`$61=xctT&v#a&es%KxY^E;~@-"
    "5uyYcdL1ayaa!sf7{O(?H^5w^0A7sv9Uw3k1;pCaD2n~9`U2%r^e5UpAkPkzJGkn_%iXy<A26Z#Ky$R#_-"
    "sdX#FS}o$F`u4|}D&lWuW$pOeO!VaM6^tX-yLHZiv9s9r)FuU=LJrII{BIxga30pTBhL*x|~<?6$<S81KDOU)sl5?P7W;c8("
    "fd^FTElqK{wxH8y07z^IV=izm66~BT_!Kz>)b{-vzmPCIeMUdNprGb8d`hgOG^e`t9cmw-"
    "A9k)Afb=>T@v_=o}y;;XPVx_mI*gx!s&Jib#JKaURM&4de^;`Kn{9v?nbaeDo6p3YtHH;09Esq_JU5h=9y^Xz(y^7t7or!IY"
    "O^tPk6^=2ni_wYE64CGeV!xRG$m{Kq-XvFZXE+gOi2cQ?YaKBY&4F;sS@j{>RW-"
    "TVPT2w5Eh3E)&kMXzjh_{{$@yFhb`|r9&QA}eE|ZDmBBC4-B=&_nhtr0ih8BkEhP2Sd;MicPU|euF-VM)$zrvPabubRwg+4%"
    "9BB_wyfop+%frWwLfewLMfs%o&foLESNERTBV&+aWY7MvES(V|MHK)6C-"
    "6`m<acQp^%p39R`YZg`e%fg3=z{3QXk08stVFDFtb1%&Y<z4|Y#gLgmss6c{+Jni7u^#b8Z90TM7R1)e9~XzmGo}8t=!K}FX"
    "yY>*?wWwu#TD;%!$Tly^6kC!?n8V8YNDtD9@H&in+vr!dc$tn?^Qr0j?A~lX*qwq{mPX$p$1t9wqt`nTc27rQrr)BYY_|HdG"
    "=M2yF?r52gs-#i!z>@juvVtP<7$y@pIe8X-"
    "9m2T6uJ2%HFP2+RwN4Ez&l1o?GdZ)`p?t6B%GjP^_$ffshx$>>gTf4B|21D@@7@(=o4v|4m}^lFrg6^eC?&4}%S&Ay5Ki4pN"
    "kJQ*K|{}8(s+ZUT1>l`Z>BjMc+jpmL%_s97e{8L_C@44I2{p7TD9^2LJ{Z^ti%6x3(H>T<jwTxOHb-"
    "#iuCFDWUK{1(_Rp`L4jNIWgt`a+pIYbBO+*DukFp-"
    "V89i9*_9{w6y8)_DEL)U^6gJpxE;6c0xo&|poQ?|fj*e!GtS_tifaLDDr>cEIV$3V3}K6tePT=Uzw+mKef<96upj7H{hGp#k"
    "r`eaqLx5IXOI`^DH?qay++TJ?I=hFTJ|B^38%SH!8H%4#4e!W=ESeaNYxa-ES*Ge#DBFy<Dx+6L~S|J*Vp7Q(qY5mJycTez^"
    "xY^tTPGRS;o!{PI#jJ7WC!>b3U61H3wS6k9)>Br?AEZ3eAV?}wD9?|Hoabansu|2(+NWDl+sHKJWnv^zkoW*;)iA7u&xb~Y3"
    "Wk0JHwK#po!}LGEM5fvfvv&nVHoD3^N>17S|o_P3?#u`rw0ZE+QT&$3uK0ro~-XSQk&!8?N+fiS-joBPO=l75zZT@oVya{t>"
    "P{4UVEAR&i)4fg>Og8MY~03MR!FnMW04LM}J3?#ePQLMejvVMAt+|MjJ#kMt}Ny{XTv+|A{xz%jsQnJGeo2n&UW2>=gEV=-"
    "kofH=~JhT2HHw)842>)w#-"
    "Nxu`rtdLd>NhX@yWlW!5(%Kc$W!@LjZO!Q#t54oJIPb%bbq95$}O?XMTZdig=8W_qPdLEn?tPFeJj<>)Cd?U6V_0Y@60^}d0"
    "CXxd&kvQZ@;9_7;V0mCtpnssT-"
    "p6=ulrmSCgw@nKVA=LR_8B{+Gt_zN6me&{FWns8K<}s*^b7kv{WXx%!DwnottQd#(P7bXkV)g<a=S+xLpCKw<D!@R1%3-"
    "Z70f!*EA4%8XS&(li%v^;w}Wij9%WJ1Q1iRd7ILbXzFt$cZt8U<r!rA~BbAV5i=Twj!fgJ1q*!Ds_kzvOj%6Og+uckxpj7HC"
    "Ie^STz9p6tbqR?$8SWp>8h#v_5h@${6I>Up7bJq~@sfCYY&=>34WZYO9mrIq8&V6&kEBLK$gO9AOM#O5UL(7?$fT?;)-"
    "@})J<m?&)OGearu&b3$<6MK^X_{YVa|PiAetxIDY_(jKKd<c#InI9*NwG^wS^vT5~~h*oH7=U-"
    "H&dD#wr@cqx<~!zU3eC8hYQ{(XQdnbE3{XTeOE*AIxgz4ns5A>W4I0tEVnk-pT3Y4$?aDiQo&h;gXMVzu0taGiDxriQ=is<b"
    "I+Fp%5p+-NLEE_e0ZQJ}k65*d>@Ycn_a}SHemB5Rg>{>>;$!ZloAOAh!bBp>YQWT0k=83Zx9k@OIxp6Q$Nm8`}-"
    "T>}lRKb68WXk5+kmjm<(@9daDEw|l{jdL6v&-Y+ko-vh4sF}&YAaIt-"
    "()1s@Q+oSuVhobwUTi~lOKH4Q(F`5!C`KUk2FYTlLR<DUic+1@)?hU88^TF<Jf3`YWPtB_4K_j&>N`Ix5(B`Ngl%mQw`IeMi"
    "YALQ0KJl6Ou90orM>Y%FjoCtfrwUS=$y$)g2Z#<t0&yceK3pvPGqfSpJY<K?1P29k24CX~@G3Zlug5C?&E$zl10*|QAU^_k0"
    "*3;t;O!0!w1c->JP_1%W03K{$ZyUyznhh<bymo(Z|}AZrxTE53b&_w!j&Pd=6ZKL-"
    "7gQsvChBd|MHD!rf9Kfm1rFxi8|5B(IU|dQ6>7>KkF~@JNP;LpWarlt><{h+}1ATE_HG`C+%wXb*r{@-"
    "7E*wW;SN&806G30MG%-WjT%9Upg(?VjE#IAK=SGCUUpgM7ABXlMd5;sT9;LaspY9{6efE8p58F!UMwD!Y}{cak9{cV51-"
    "(+=Dm4<M8)rO_V|}A<K{vNHe53Trm$<{3LKLunVZ;l6F%sXv{Uf8&%CUCI<b#5$3H2&C5D1oP&<&HgH$D@7#>A;T14(#Loj="
    "I^16hw|&vS56Sh~f9XH+ulR@jRsLvrv-"
    "y3_zv0dI>U+9(*6rgaxToM!FlUyX*4}0nunwCA&Amo8W0|h&!yu=ssk;<i=^<a0(n}-6`$86BB!4%OE;4|-"
    "#QJO(<``X&enl;yYEWTnFWH$)N!}qQ5ygq0;dS9UVK%%k)GlO&jt4sg#o!9OFLnhTfEGg)^fPh}S%*wOy27SQAQ@oSI5I^Wq"
    "rcNj8H<cxMkRBp`O7S4&4+s~W>2$U*(IEr&J!oS+u7aZzIRhXdye&X!b`^e7))KsZ|Jv%_u1ZW2@FyOa@g>{dl$SVUKcN)7x"
    "4DOWu$>C9^#~i%{I4_+2bwGS`B=$*~n_F)f4r(8mskFUn^CVJ#xG}Sb8d!6c-"
    "7IP@mrti9}j*dsvBW!#txW(WU4(dLz|>vZ;&Ya569Xo>)v&ClF#&xKTI~-"
    "W_ThqCzW!xr5)Z!q_u(1=<y@jHW>e^aXMn*@nzPh9K=Br59*l^;X7NBa=DB`~;W0(PH59I%r#P$;Tbf?EzVp((CH&@ld}IG|"
    "LwMi7!NRfh+WYJYF1K4{vt|WYfy%jOd_fvuNR{8GY$*^?SiJzw;J)WxTiUI5(xc(<$Mcv&-"
    "A3tU}g$(=rDe5A^){bnTg%LmjLflNq_ZG#nZ?nUINZ8JW+WWpOqS(~e$FJtixVABY7+CE`zbL%2y;4JU;LgtCQR1{VY?LHF#"
    "%JL8G?Eo>Z?4|{~7=n$kZA|Y>}cQyxRK<l&s$|x8}8!!T)Kp$<G{u*|>#6Zki<|dPY9@=M_b{G4&Z8{yDqmJdab+@^H+(O;}"
    "Z<qJcOYT?p`}zz01O83_ou4d9MA;}44FVfK_0Rb0;hG!ynf%}0KCiEr-FxazbaTRfJ3E9k)AsFUKvVNf*&JrP)vN2fG)3#Eo"
    "=`NUrMyl0Efy6=2`71mFBciXon%S27&DwcP35H?kdw$_<VR?qngl}}2zL!9hHr(&hw_Eq2Nwsc1%tt@cw?NxS7OUi4Lyy_K-"
    "wbZk#tA|`4qSjI2KqRm<dkQDNsYJrti=tXuxBJV|Fo5nI3e}X)A@@%RX&;P8a7Gn0|dAt0!&@E_sr7*n968em=O}ZZO#_e~G"
    "^mNP3Y!-5&-wUD?m*hy9!0a>%Ik-"
    "b;6$Th{&V%yaTMSM9d;PivUP0ACPb1|Rgs`dKZLHckDeR8&^Us9afEB7PC_3#0jK5i8OR-"
    "2M}jj~PiPqnA)MDTdlbwkKocRbmv854dVcxOx~1Z-"
    "E<@Lx+Hubufe~cy??WS`?+x+sGc6xjRxDDe$*%e?d~652Vm^y@!5YPc-"
    "@)myATSk9h{>?Q9)`{kF6B+k(^B+2DM2a)GCAbKko0Kv(@>mQ&sfFkszJ^fSZF=79fC34et8&%G0HzummzUc|fXPKH_I+;vV"
    "Z=eIrA&S{^v8d$H*&OlS$jrV#>{f<^z+o8tPp~?%nw7gV8q`KmIFx@&}_P@FE+-&wWlb_i}H=t$uB-MjT2aYg}EKU9)HV};o"
    "nb;rh0N#5#)IAgp9Rm~mjvv4TYzNv4>@Nk_{as`~vIrT2bb+ahBI%K*YLb>p@2_9dQyRUDB-"
    "n3Ta~H5iEo+(e)hcDrwqM%Wo!-t~=eLu?ZRaj@&%3{1%SE9}`+AeX`qx3%Z1XmGE4|s?a7gY-UOF%2-"
    "Efz>?cGf7TW6V5+o7Dzb}jptHO<NZ&R5C2Ycw~W!L(1cy4oeRxVl-"
    "1Dr4mLQVnUhsEa*>t9*KXROAttgB#C2VHz<EI6@CPC4HBgOqHa5lk3UGqzqovk?@Gq;U3{w_++SUhzv~&7R85QiP#f#13Ct6"
    "iWWqDc*(Dj3qV#2kWt8FwT*TR_S;(Dt20JzW2N!MC}@r~Z<sNwjkOKhsD{1Reg^E^+?nrOaR?y6M(zk`r4#NW_q$7Zn&){jF"
    "Y1{d=lyY?yJy_B?nvmZjP4(J^~0T_PBLeU-Pn%U+u>{Y1JW>+xz8wXT+<uEw9T}~Y9sZkQcgK2r<dnSq|`yYCgc<5@^O5F$P"
    "Vy>4(uCdCR2$apnE&e$?2Qac&ae<1=zVJiIN+M`UFXAgsc7*niw)eoADReP^=(E09oxsr=XqDDrjCbiiXj5$aUnZ%IZD!>v}"
    "e0vhl_!ZZ0&xK?g0dep+SW_TJkCoe4n9dEGJYRo4W{nBkrC5O|xl{C@sCF#R+B9se10?kmXZ8~$-"
    "fsY!l2zo@VHcfCcxjVka(XIFQ(I^~^*@Nz#}-K@7}Q}c?E&sePEdR=X^8d57Nv*ZVoCp8e~f)~(y;Yb&51$&R-"
    "nUY`yugS4w9`YqIg(yaR1rMqXEqfr;C6pp`IXE0z=QTbLFAsjZ0xN~pK+geJR0j*<k#~^G+re%}gWWa=lnLYvtX1c0ae57Xo"
    "gReEt}`&RhPl=Z!WLG+#AWOm_7gh?IMF4@=6dcN_qrSL3VEHpIo=`fu@~?)KQ+AC{LoJMp>Gp?87S%&T=p3F$|Qi>E_Lg;oV"
    "(j;-"
    "~^mGb_Ouq($;CSta;qXX{^*0y@z&7&83c4p2#`Da?imX*B0jU4<l}*0k?p?#n?<k`YhF%icy!r3Nn$8h^a(LAd5BO`hR=24U"
    "k1ruxBuN@GRa1XYrqCBUD6hB5UBawn9q5)B^Gc66#D~M__SagxXO%qs2o~ozXp`lX28g%;x59Q?MFY8>~3H3{b{XJFC;rIpW"
    "}MAz-78?n77ba(fNHjplfpy<^@bnC~w9?-Km}X869oUL7y9hk57RX>N6wcaJ&U9nU%XmoKJR$*r|!7IUkS-dL_%KvN&oTIvp"
    "<sjl)#*lrhbzraCCEsDJ6vU9!JBTR%DOsAr6!~N!?-"
    "jR#QYGjz)Nwgsx;tagl#PHS7;86O|^<clC8{C8s#crd+(9)=ZeuLM#0hsw;mMRVjr6CAXL(Qs<*B)uv^pW}vNUEO3ahSK6xz"
    "!9=)vU$VTPvqM%)SWRT+f-~TyuE0sM{5?>ZJR|<-"
    "F9e=PF(!uNCx7Yp<zS1F|@yCwrgZ^)3Lj&E@`fb~#<0RL(UpzC`;dd=0;w!%fAUXL!bZn0CB|YhBelN^xb4Ov`PglcEPHb&m"
    "JJ4UTaV*Nol9q-U<tqv-<lTWS$iog%3{&_q6Yffz`n0ZSMb&J5i<IFvke7-)mSt6*QzZRkL>9-1AM&`-z}$mJ!-"
    "XqdVlqNy*`!rEk*H>*Afn#eU;8C!rf%9+#6M`jkQuXWTC?K<{C`>`E`be#k{{sfFw+-(I}w8Y)xo^$WGPr-"
    "v<xR2c%?kRVxJKOE+)`FBm-Sf_LXdlhFU=Oyl+V`x%u-"
    "U^vF>j52M%b93%lbr((?+O2m3GP<xtP3O(xmR<4I#HM87#L<WC8b`Ezh1}{$bKE_vs0AG5RO9j%q~7)G@L<nMj@ozfVJ43HO"
    "CmJ{+nSdKMgkAI2JDHl*?abQ;<Tt%znqO*9UDf}8<@Jfe(N@2eTKK3bBd>W%cZ`d2-"
    "_F~T@+sAgSriTMURaIlqRMeK_982gC*%T5b34|P^MXPvi@(4L#cEex$%*{$MMbW6Coff5Dx3#9jY_^WC-"
    "G3NysWE(r)zG02FvRQY{L8fo+F{&C*^=@E6BejS&QDxPU3JSOU3_9qbm{y!BeCO-"
    "(`y*zgJGen*HV!u2j`5f)e|P+uT29rbXlggvj1<XzL`xz<Yz|ijC+Zmbg{Q&~V!g0Jn2EhZPom4v;b;fQ<y_E3Bw9mJ)E4Sy"
    "H5v5$B<&`=;8u`WU-aBYU*iB|R#9`9dEPXv`qn(_hQ-"
    "^(!BUsl=j<=G4i;C%Y2);F#yhi|#n7wEoCVG_NVKkS^#$Rj{;<#63m}KH0YmMux>{+iJJ4-8%{#_GBWmo@E9=j+e>6-"
    "Rr;6%yc)62gP983O7u$-rh2p{nUgvv8ZgF|IeQaAcIeV9x$dqK_n5}ec+NCd0L#V9OU2-&;gM2^?hYg>A+<F+Q9qf-w_(^Om"
    ")(p#qi7@dwbUQj5yr>0Q0ez;#X-%{}nyk0g59*51#@J(UW<wxm#Hs)jzOb^{1MMVux9xy1aJQs8%-"
    "!#PaZ`Aez24qDu!So?Ro}rGLVnOs=6?i3I^nGb&Zr0E_yaDzCosliXPlGOxePmwv&UG1HQ9^+JATyb>H9Tb>#d$qe5Jj-"
    "S^6R76}y4qzKuj9wYZ7wVdfW|ot_K%^pc!G76S8GKvX0G(65cdBHV7fkPAlNCzvL94Icz<a2VTzrUGhQhV%q_$_bYDJMaMVc"
    "<bLEW$hZ+rA$%Zss*))+GBXRL-Z?pg3--5X_#gUbBl>uWvnUIU7+TUK#_z~7C!5f4&vr;Tewr)eUQ#57<(447!XuV=$sl}d9"
    "R?C))T$Y?pb)%|G4?wfV<!60XcQm?q@spPWT$$F<Y8%jMl~zy|#W_%c9Lvzbn<14KgBEkrs(Bgv>%uerMzlSCH$&?qg7<BQ4"
    "Q~sV<aDo%`ED55R8=6CcBi!ezogLd!!{!049;%LU)U#C5UlXcIIM68Q=w@;IaeQU%F}Bp?j(C2%h=MQN_?RXMG`wqE<AmDXq"
    "JPxUOu5aX&5Z?*@9#9-dZaKllc=B@TOpvaDJu{Ryk%?kZHz@6{z0+xIL1pUSR=6-fxyLa6rcMEh+7q^V-"
    "xX+z+@OPwj9@vxY{Psi00N2`R7B<fsm5s}KCH<(DOIxY(YIo(PoK2o6y%h6^<AwWtYQB5q2uE?%*aeIX6xEjY=p?Eil@UmJG"
    "Fg=TOe`U)62HT%fTED_s!*lS=itPkAAEqN!!Dwe(FQ<J3i<(BXfrYw8H}_>DkFK2CQ2H0pn6_)wRYN04TpdK9GEvVIKpW|2j"
    "*FAelT-deXK*^y_MlJJ_j4l>vVuNI_A7_B5pdk?fTF)ecZut<AdS19pR5lx@le7eFE(>!l~q_u-EZ+QTq$LjH1>Pv%jgDD~&"
    "A1UcIosPs;-|6|YWK0!lMENlGV;6rT!(gsJ@NNTJ9C?jf6vUCUHwC}tl_?9-"
    "R1VN_1I>)GH2KZ!*|1>zUjP}%T@(4<h>(6(TGd@hz3`+*)t=b`^VB4<E(^gD6~IfAT4rXcakLnXU9NIk1sz^v=FpIRYk-"
    "b=b|G%?l~-;Dz15U@bTs$|WuZi5$9hh#orf3R(*7$npfXC*Y!4d<2f-"
    "3hq3ivb&dbRIfqoGs2&aN1Ii<vg=D*j??+_G@dQRnhuwE;fsp55PbeW3HZBU$14=wyNpX<%$Dd@JnhToffl*(}mA`Ren>1j5"
    "OwUvpLv@%nYVHlZ@F+x1cRxs{vGI*zqJXH~9>%IuG$MJT#mT-V-Vkx{QbM1z0W2$9|&c(Up+M|E5z`XdwiBft-"
    "<tDOZ)K+FISJ{!xo+W3-E!2I;X_f2OB4IvQJzUtkG?%%di4m9<7#hpq2cYP+^Q6nf>N{n3uVi_Gs-fD~@ww1p&V<ur6ELn5b"
    "gSm%v>(w=8`u=CoueH_fTkoCn}ZdNmY84HX;#x1>zPUzFLcx??#yFtmIESEibiiAp?#d|_AVJ$E69V6$sblh6DHY-"
    "Bw_F*zJ&*`~zB^sx<Q!Oc-IzYA~b@Cu|5JjvA=L;VU6$m!Re_|W4ZdiFNhW$dXLn6;d2cs=v<{W4(Sx_1(E0lLi4z-"
    "VZPz`CNw9(o*O@w}!1UnXuO2!m;#fDkmoC{_oTE(sIV1wtaZ<Y;n)UvzSBf$$-+FR^h_Fj9By$!w&bL~-"
    "fC%YOD1!q47lNtiApSLcUW1!K#8_VF${?upddG+gBduX7ks;{n6GAo<pEb>MvrL;g)#6iLbz8-%tk|HvaW4XO-cQzyYn3=;="
    "ft%h>ccl}-g+@UKJpg0KPTmH}u!s%eOyRk~U3eKh4nKs=#M)v-"
    "u_zY6o}o!#fYZ_b=sKyFd<rJ6uFO&HD!$rSU8FuxV_G9^o_0$!^eXx|{gjRyMU3IVl$e>v>|o9}&zj%C`HNc3tU=aXYm0T<x"
    "@JAHURfWkkJfwZrFGA`VC{vk$tbI}Rm^g%_vSux6nL#<UNpwSKkKW$Os}AS)8=TowQFi86^Fh}p{xfp*eB(a_J}#fH9{14>U"
    "X3CY_|qSa!1(#@PgklE0~6i#+;!C(b?!{)I_Qv7}8WSFL{^fO>o4x@arHF9E%skQT#f#8XJVwhgY0{g|XM@C3H7>RXztf)gN"
    "*yUhASAf}J)5p8BPi1OvQdq%u31JE4b4TH~xMu*;VA4jTny9qjCO-a9e3Jao)Vce{JReFB*r=i%^?3@G`bd)i&^j&+-"
    "X4I}Px$f|<QXM2%d!hQ~WR;{IGdUKtT2AogO`-0&XQs*gO<)ZRr>8|LDO@t-"
    "<9pI>H+$d<=IHoxrq&HCws4%saYy$N3?~kLqVDY_x7te+Igc3s+g1v%X@Bm&F&xTDw3!x$ODzXI`kF-ZBAej*x!H`#h%YnUt"
    "C2|X8w?e2@VW)4@oZ3+ByygID?9?%%tT7EHjyGGI>mZr4TfMA<7HwCs$JwXs0MJ4+aNnKIUFVOZyBWZb%DL6tn()7JZb3J_t"
    "GM5RA6GlQof7bdlfW(V*w3s9R#xjQSk`yoDZ&_~qk2#675v-"
    "xD4x<&zAUAYdWok5O{mK+jlAO0a2?sLOgwXp?nb8oei}$+g4>-"
    "y79igebBWT#hw$8R$?(U}tWbf_gJ9nv6Fi4G*dchQ70@&&j^0NOAPd0=IwCcY0!T`vznn)It6W#&)eh<o71hdVQ?<KV8Zi7r"
    "It4U4)3|FSz-PC@d~K$)x>&oc-"
    "&QVotIO>h&_$Vn`TIDtoo$f9cb%7z$6vr1UOD%GqPGE0_Jsb4cRs+2?qlb&KU#}`Exv(oWHnD4b&ThFC;dIV+~?qYCzb5VO!"
    "<#gU)m<}VhdqAPx7@Qi@5h}K6VpRlcAZtK#Vqh20Awbb&niJ<|AK09_J^XhbM+}hHt};mC*cP8GJOB8hegzM8^PS<VS7v5Aq"
    "Z_1*9<@8Gw|PQKd4x*(XXywY$1sCA9K?=S_sqWT%cA#f?$MStDXrG$)xCOa&}|rga&*w*X}AT>Gf~(q^61aND&Zk$XA=ogvO"
    "3n7<<=b7?1|!#l5l!6w*s?I@7Ne5;BTv^JSF%%8>#Bb{*&+Wk6k%{`d*qEbTHB1h%X(i^doxKW^l=3oV4qy@JJ-"
    "s?SPGBEO2dKF!dj?f3e?&GP8z*Q;9OOQ_~;Huk)negIJ>d=1t6EJcKjDu|23l`KBtqPpsqe1jFav2HByJS+Sq|8trD2Zx2b&"
    "L94&8rR8PG}6I@@)OS9y6L5OO3~{;l|)ZPt63Y9?;bh>yzbyBeb?h+bisY_Eq~im_jlKbr9z_G}9yCknQ#?aES7D47R$<8ek"
    "Q)ewrK2CMIWYGin>(^oe>(eY;jnJF8ZNX)7wn<h<Z~mNZ=aAXE`{@FqC!1uiYOimlGF@PfNCshB(TM7k*bjaos~gm=82tV0I"
    "LwM1p&Gi*2oFjbmh75q6iA8QKf#A7eeW9U+JEZPyR1~Vt1%cc7AYWbs_L+Pg+QbKBJbqtV(s8!RZX;&eW>+19MhkDegZ_G7r"
    "LJ!q4r<$k17&3tsjkMNV7h&oMczRyD99VEOn7$2USwp*uUC2&r3oz#yYpK-"
    "(k~v~sHYb}E%&@t`Xl@9`7QMRu8QRX*HmP~lV@g>iNiHoPlk!L##F#iv_{lfnk492L1JT@0wlkZCy~9jl$}j=2pq9WGr>Q<v"
    "0(F7xO(u{hi8e%-m>ssmqk=2(-1s|e6E+g7i)Dq0-=SC0oj_JY(YB~0J(RM@z2yBet`t*-"
    "D<>hbN~$B(lWJHi3OnAf{nqm7ee_-WH{i*R#(Lw0;hL4rf#zECn)w@gsDM=m-"
    "t!1+mbKj4WbL%}Si7NN*8nAs2Ft5y<+Nn$wYe9%wuWh$ca7Ob709QZdQ+X%H)$2Mx9V`!RM#lEl|ynV`HWOXIw2Mow+g9*nL"
    "NU`hV9ni2<|Z3kIl@!VwNy<7y(kN7oCp2OAV*8QTNG_WCrpA(H7jOfB0_j3%Eg6{3~`EHrx%XjAg`hpp1L4<+W%UQJ02Fx1{"
    "89YuNEiIknP4SqxY0!dsdQTMlalwVv8W?Uj}aKEH+fU0pNE82x}MuNjD$!YpOBGKZS;z?Y7hSIh_I3-"
    "hh{&U|A&Gw+z^V8&(UXtOQ+RlfPfIBHBVY8j4kTc4p<gf!l)HPk}dYPFpDTp0v@y8`<5h*U~CCsu@9E+*^-H<%d-"
    "0xcKi5U|{TfG}P%i(y`oIZpSX)6+Mo5isvPawwTd9ww?2SHg**?9fD=@XSDvH?R%ZXsk6>33hA%Wjsfd{m*ZS!eOze^j0b<P"
    "n0joqEbN_p&U?tDCyOv>MZq)ifGxjHri6{k!HbXI!Iry-vZ`H4K39Ua%>4$@j2tZ@z(fZ1WeovnyC5P_-"
    "s4_3Oi`5G{%587dKqvy?#I+19_n8SG5U1ZOOE?YHeVP<w|Mgg*;F;<TX+*>6lnvJSS8X&hUl#9g$R#om>Yl1NW9)&NgLz_7*"
    "c0m^sMoraM4JpQd_J$*I$12a+b|6E@K_)GqiLUxGKqbKw;J0Nabr2F7THmBuo`#7m?B@)bFzw1?IWsuk4P>LWFc_77ZeP%oo"
    "T)~|yfG=gcK8EIfgYt8p&7BHgY77OV!67u%F?KveOkH<PIoPExD=eG06c>-"
    "Q=!%1?sJM)}=PE98r<kk^;I9SjRYn4?EI%pcu#a^Sdab7P6hMQMg4$jwAIVY!*`%6ipE;bex^G_p*k%rtn_BK<Lc}!2B^V3h"
    "LNmK#q4LOS}0miq0C<}c%J6tsUIy5<yBXlj;IT#l_f{9?b-"
    "O(bb2abCY*@#R=dLs>y;z&9~LE1^S+)Cakf0qlvt39JAYF%}S`VKgwuXb3Y;Io;aU)B|)I&{W0Lp7^IN?kWy$f#M?B`aiSx0"
    "`?!Z3IJjXNSRfQaM?ioK6mC;zUP-gnkMwH6Qx9piSCm;B^<YKAN+^Zy$mMMU44+a($(iQk$oW>LBI0Tplu+kQ#~G1zf1YFNi"
    "$h(sSL|r_3lOH}i^~N*ANQP)n#P6ar~nmn0yKYY=h7GO+qLq0yoE(CT1Sd@^kD4Z01TfHp@9q7L-"
    "!6XYba4w;JdMT$!ArM&WB`J~J%)s$JveI+^g&?fb_T1XqFoz^(G+sR-"
    "D5@gFnXkOMV4KML5IAC$u@j9?T!cK2jvOC*j?WOik`?!7Hz5*ZT?PK5vi|i4Q&_!+2eqn93dRw`{f>xO|P0U<j6f^GY|G?`V"
    "t4Z1fl~D&PALWMfDJiWqUVIC$b}s)ZQaCb&d(75hQ6Q>TjLMv#d(x@tTi^q^sAuF9FuupcSRxB?J=`;_hF6C&hK}IhunAZxE"
    "CR3e-"
    "@fgFRz`Ef%qaRCIggOi4hfS>%46ZRYD#ToJ|t9v+DcuoepYj9{j>ubq8EX8dO(je@)+HXEyg<|J($62^P#E1#9hD&4q1;a%y"
    "z(dN`Ut?u$w{?HMDEkrR;3*y>a$!m~^;R-"
    "SVsl<^r>}$(Vbfg9u}#UKHq}mG)Kbt;VVSfRx+G_aT$FiLTgRc)%Crr$;_;rN9U}vdQ7Sj$-"
    "mNAL*rZ4Vs{LP%S8#+D$emBjh%sHt{n&Eu1>MCX_Z<4SxY?+yu)56F&p1Uxbc??x~1oM_qJ-"
    "*iPCd#mPnF;jmv?DX)xI&MTr?O`WP<S6!`vHeb6B<Xjta^pegRC5=JGe&dgk177ib^Njh;^udLif(y;IHUe{8gl#_rAG&W{w"
    "~~M<7Q>t^tiqOVy)d_#ear&pA8_VYhG87iTk4d)M9ZgLQ0uENlupWfxug7AY9L(}i;3$5Lm0r{j}(e5;G*0)b~u}#ea|d|Jm"
    "#6hK+P%X>(D>xshi|rGBtS)Jb@zShMn-};40|bw~)revD$FcEcOb$h;Bt^g739JlZyeVx-"
    "?&UBqho%<Q4J@IZ<h@EK{DshX1v{hu}s{VB%Zg_?7fg`eE>+>_%r}75D-N{?`=ldL3N$OA~{MQbW5Iu}WLzz-NoW-KGKG`2)"
    "SQ-"
    "<)B#GxM9Ic>!#>qCpu4^bWeEAJLj=L2ZGWO+BI1Q0~EJ@JebSJr?VW=Y_(;MqcL!z}s!ZS=<$NJX?hQ#cYC$cA1OxP&x+~-"
    "vlZjT=aM{D|rRxMTr67dw=^j3;qR5!scRKu?ko^Ovb*Vx6p&=3bc_>Sll9tQWI&l^jb<Qw}pwH$njwKvz4o`<Fe5GN5K~I{c"
    "YXnny=S@+&Tq!of)!vEbQqPY}z(+g1t63dziz_iRMgm4w(N;_`RWKSF?dx+)N3bbPry^5Tg=o^|n3-"
    "{wa)pK<l7s+CH_B`Ul80gK|KwAm5T2N>9Y*;(ei(aE{N%uZgIUg<MsR=T5VO!4SSO>zU?^&0L^|(Anwx)Ho_P^@tn+`#lPY^"
    ">5#13+~4|;2H5CehpiTjlf!9<$y3`AdH9q(YMq1G~xrXy0l*UF69Qc+Ae<p(r5}ZUsNcyAQ;0Y^%YotEp423RQsc4(i_9nyM"
    "ZbRXx&o4(*3}Qm%;Q0jZ@IQ7mV{pl5yDB28=z?=mA`u%aDzi`W}6>UR5{s+u97RibiTX)fSM)+mu?$cX@)GQr<0<l&*;N#Jf"
    "TR;TB&J*fD$LDA$Y2&3$J#vhCPZ>|<swQ;lJmgY-Xils-@OrBYI7$xbBuw{M$-"
    "+Ctwh#v9`~a1y_V?ZReY{jtX23F$EfOZH#BW#CT<lSCT!yjFSxm)$^~CMU_sl*};oG+@eK;7KjiIqF4~)bapp%mn*?sYUcmk"
    "lXF_VftKsBY5ID{igmvf2u#zpMX<b(@*Pr^;MATJ>czU*CYB9ZL2m&E35I^MRfvDYBF`BQcoe2^>Rh|y);_#r7dC+@w8A?xW"
    "-rE&qj(xZg7)ey9#$6uDKjbu}7H!OfKd<y^O93p1*}^ND<U(vLtz%s6|W<%?|p(bND#C3GgF@Kf#V*tFdud7kI^m|3B0I=eP"
    "NMf|w*`m4--%rQcE}xv@M+J|w@FU10a#%6fR!I((l0sPoiguyIyPr<H*h*jJmZEz`C^PoL4QXgA@l-"
    "vqNbs~yp{Ys<AM@aG$AMYO2)Q#}uf&_T_uBI+S!ppp-"
    "|XPI1Gj+2)|B0m?0h?clo$Rix%OYupOQjv$;Jgza90=j4!+Z@vQ5wif&N?}d|J!brS%{i$%U<VO$EO9t=I9LL<yBQyW*MfVd"
    "@t4>IY%4Yk8wd<pT{NYZ(mLrgwC(`;=-*VHq+C-"
    "hwVpa3xGF(w3cUDOi`Sa~CEwFsu<+@|6+<+u!Rx#aiCo7TZ|%2UTN02)HM_k%*q&_9vlrV-"
    "fGVciL&1ap{n0qqegMYQ4N~m0xdIv&H5VBLjca-{@cC}q2k7{_N=ap-EX(bs<DxCL6t?nle8I>N?l{=MC1xO#fw>BAH50hNX"
    "etNwkQ__qAa4)@iIiZs9l{*gUV+e&U`u=nRtVncA#^r)UP&}LileWPv&bf}`F;p1ZiiGZ0%mYRBIPpjIQg6`!7G}p+*5qDiM"
    "sf2D*yXqa(BT0s_B#9GDAioqqnic_z6AK*<5MfGzlvUczz#ij<p>O?;gzl+4^REwcbG+od++P3uIB%O0+(iyUo6kXm5@A&}D"
    "D*v3k6|Lo2Q&0kfV_3MpIV1bL+NR;(Z{7Xm^xei8I-"
    "0d6x}6Yh5p(}K}~FS^qy=*!eVDjjv5>;tx!M06wsVneue_)e%n=p}C8>#^oo8Vtj(g7u7q-YJh}L}l~`av!-"
    "Uj1(`4ic~|ICEb)vxvo4%zAgJoGiae_N-DLbx?Ft*8*T{m-q2*df<8h&sQ(1}YY!gu-"
    "0)$?L(KK&4f7B1WL{v1wpKrDlr_nkW=*liK@WF=?H2^H_yJBd*KA>?HD3aE*D^xJddREy+DOgSR;pRl9ZFVZgPcO1A|X;6c("
    ">_<G5o_wZZIGU=55K^Y!cIt$;dpUC(%Xd57d0B4E3IzNfsoZ5+jI2;$XOP_+qF`up^G*+p%6?KJnO3^a{EeorU&68=%F|G-"
    "wxSpsC_b(S}x^C*6@8n0J<ZOLmm{f4Rzoi=G3VA%TgGf*1Km%ci&0mp~Fp(3>NGG(LdumIS(*WNw0ao`LhSmTAST6jlPvC|Q"
    "{G&b$g_G1+Vl{rqp^PJ+LaG<NB&bWz^|$^2FwpbF|-"
    "C8{izWAY4%lLm+{A*FWnCf_S^ovX>=+#a?Io50>+#xjMN&yY{mA)hu=wJ3~QLsllg5L1YB#J+Ie@KW%-3OIrvhAeIkH*I4-"
    "(ED)LOVQD2C-en>LdXcYa27hZvNS<DFR^lId4zl%?7oOHR5`35YJRn+x&=%jC2V-6c22|f+`tCQAaVb7-"
    "QLD>Xq?Yr3|Y;Ju)AKs8`FUhm%zt-aERg1xpje|T=R!<#+VBnl^)D*9oVv_AJf_cC2s-"
    "4eWLVGaAh34+sTq3jTZk19ff;*aeiGyjLhIlfZy(B+p{Uah$b;5m|yf-x<1X)Td77AMQtRjf)kA+Tw-?kOOOao#*0GR-"
    "h?b3h}Fe%VLpapPthcF)8D?`9?2zq6S|2PL>Jm;vGhRl<a+W9AZK1Fr;JigD5#nT5_m17mZeqD25URO?tQ%`yu1DS8<;u2(H"
    "MwwzOf5h_L1?)h%*V3H93<8{{Ln?h4$TU%rv?g<&Bu}5juB}UQ7?@J7HE^I}Yg_QP)C7-"
    "2zVjB@L9q(kKxJQvSj>;V(w=MUF$?X6HV#E7-"
    "=Y1&K9^DZqS!{nnrndL8T+p_Y=x$@@en;!QYrs5tabKRiD!;g6whr(m72npkek#c*KA|F?5CNAe5bg|0BMCDoJWz#Eq2vhpx"
    "_pZrbEth7~@Dt8rGEe$ufS$(P+T4^wbE!tB}1!rihPt>=77rxgi!#A=RMT`nYO{1RCz^D(utzZ;3G6F%xf%ELqr^5Z_)NwsY"
    "8w;Hq(srrsR1<org+eMz<b3iasgd+f>>>UV`UpSy4*cUtwa8;`7FUbYpl`>pCBcVwGhLWe%w2jSotJ(^O{WS0J&qvb$*n{tq"
    "HCyk5DBiw+v7!G-WSlei?ESc8z9JRnDf8%?d?c&!4k)dPsDUmYiX%;SCZvYa({U<@N-"
    "nDsf<w$DxZL$tE)rR?a;I~Ox+Fg>yY*Y?%Rh8uLw=mRUZIEJyD+m9~0sC2IyV%MtT`Nvo7f$v{OLcowWQgX_7idEujX~tw1k"
    "=vJ37hnLJy{BpnlLh!2F;!dt#IIDLJ{<yBl;E*<xrUCuURqj1gBnF>sZ*-"
    "f{iP5K1Yg|eu<WNq>_(UMpaS{6(lypB)D+u(U|5q|@`ya}6%^~4$iPyKgnaW+y-"
    "pv3OtagmaWO1+?s?@NMQSndK0a8qWKys+!pN|N$NNvqaUhp4O6bLt0`*V00l)PqR|X%n<L+7fM*wnkeGT(Ll#2FcqK_@kVbN"
    "fWd;K;ARKDzgDc9RRw>uY8eL$+hL6yiTejeGtcqDZuAT2$%Tk{EbMB$a`)L*NMvtx4ebz%4T6dFzc9>OpLifkA&^Mre;w^V7"
    "o&}gPcYrg-!;`1%Ki@@v(S)ps5J>&=qV47{U;&-"
    "T#KA{{7ZHl1$hp#Kex`dhs!IR57VDxYB9h=oG*`L**@C4<dY~EtPS~M&+{dQHiLj)xv5GAcbDw5|h+fz$c5~W1c!g9j^|Cm)"
    "}G!uV#nK{RRB8UKyfPgB*S-ua`T>>Ex%-"
    "fn}uc;(W2F_*m#CsKQD<E59#NH1ddB#I@!!av#{OY!5a!n9we!JClWZLocAK(P4T!)tDlw6=Z&L5AiDWEZ91z1+U<%@ZNZ3J"
    "RQ#9pRsG$UTi5g_Wv;Le|{SsdC!j(-U*q-R^lx2nD|~aq{34B|2cb9E+My;$H=R}kDthYWLZh2<WWk)-"
    "8WI%fVKXkbW^%29hFu}1Eq>mRLP>aN?3Ud6thkqB{!6_$f$f;ngWe4OXtL4Vs`O~FiyxMT;$vHC_gn4A34E|=Bjf(kmDM*Gn"
    ")gZ-OKc4@-"
    "pA)b#!yuqR&vhsCeoqS(m&;gu{W*pkRjJTl_FS1#gR&#1mn^pRgO)LCEM^{2bwlkV0%Bt`MJzDWvAo66v8712UculwpB&P6o"
    "TD)#B<Pb&vW*&8W5176ShYdMSONzEl6GXEC}On~e8Ha^Q?XKvqfMx;VIQDl01(ZXPR#mCkZ45?c2h{MmkHIa4vO8&i$a#xH2"
    "GlKNAvzs6~^R392wQ%1{Qq4|%9uGm933w_%%vYAWZPQXr6vKPPx(lfW=ezO4`|NFDISAdQ^@*vTO_!FKIjt?&gMS~^rTiAGD"
    "i$rMJbKtZ?(bi}gG#x6S-"
    ";lz*CUg+C3qOQhVmEQK_yO{%EjZ9?DV5w@ULxQ7JMlz#r6IL|+C$x_K36@hx;9!npncWS=neJR`c<7XiW}XH#l~4^AH~dKmI"
    "ur4W)6nt9dC|>#_bJcQ3Z%mHQyUYzyNC-"
    "j&U7~v9SJHo1|sdPN@ylw{QhN<R0=HNagde;W@$|z8dr`9_b54aEl$s=4Ic44^(0hW<6bxCc%DcP;t}}vIO~z7($rD%5Xw>L"
    "U1jf2Y(G_I|!?crG%!viylUopu^ENXhrmCWDlPp^c0Q=gjif0EFKhpi#et4(hl&1Omcg9rTiE;vKE-"
    "a86~LZg}1j_y|1c&8)y?Gv94FvN9qUkFM2$*X*X!qoyIleoq@w-"
    "@n#w`y_wETG%aY}FW~*VjcG<(BM(sHY4F_Q`Y&xIu+$HAs+v(fs#H>L%Z=o_QZ1M^zqm$Fgn#&}k*tv|Tq92B&i(!Q>KDu$r"
    "aTk(cV3EKPt}BZ7n4QF2Sg7dObiU)3x0yOO%K_07@Lf>1k3xkX`i4c&^73!zkU0TYsBlqWZ|`tL+mZ?6u*M&b(S`O<EECI!A"
    "0MMG%5p`vKx{pm0BP2=eYV)O{+D4>^-"
    "FY(9(n1PXT&<sq;oApu#rBV3=yTu^Fb@Z|nnqSZB;LMj4%q%Fw)oaZ_KRcZ5Fr0Et~sW3+8*P4zpxm=wx(xu|?XDlMH93y52"
    "U<ia@qTcjQs-"
    "(;>F7vgrZo#3AD08JHRzR}Aep?*`#sfyGWayprfJVVqau7*>DvIh4+`=rK`;b*bMSYNCbRsd)U!=9sO|AQ`!$W*?Buuss%hT"
    "=l;zUW9bAvrEdoLo{KB=7qBBN+{qsc_M8YG$>$I$b@X{s5M&1(a|=`>4hAa?q+X^d0&Y{hb~(G$Ro>BeziiI4d{I7&Ca|yM9"
    "~Wtxwb2=y`QQKdVjD%4<R3i&j9%+ac9H$RlN2ULj?cc8J-"
    ";%|cpX4$tyE;g+{^T_Ka7vJ3zIdXp1i2br12^i(=O{gRqO<)QA8{YZ^mM)*XtP+QpU0%)JiU<cQ*jekwP8t~)4JN~cP>qZvx"
    "b%hH;BDBs%@r{@$H3q7>CW$~81LW=UYq;rZ$_Qnb@*4cNjM`gWp<YudEsxe(o1q;9vLf|FV5_=%Cw(xu;asqXmGH4lp9g<5N"
    "N=ZC(X;C^yw!s+X&o)5Jy92`wSgP=LSpk^Ko#T{QXh$xW{bYK6m~n8m-"
    "*olEpmn%%a!GV+(EW4Wb%7v1yi4qm}7LOzrSXzD`il-$SUMxqCPPzG$-f>&)}o+26zS>$M0ghv4z-"
    "RtOZsU%kuwgAU`slFDD!m9I>&uK)eO6P)Zss?Up`DDZ!4$%ZKI9a&nk?h_Xq!uP|yZXxEwQG4&(RWInj<KH79`y>>*qqCM8$"
    "Y2UP8+HdWr_8GYPu6A162Gr44tF2|x2<;lUb89uN`U>2#w!#8SHIl=y*}~E-"
    "v4i+q7$HR9l4*Wu#Ee|#rg1emiMz;7V9T*2dzk4B+kN);XAeG6^QdA#7lTQe98Vkx9SRl?e#AH6gYhbODjdTfV8^jlu;H#)o"
    "&QbW=8bIUo4}T1ViR$Wcv&Q*d{S3wg>(xpJ3p}d9O%}satxfIr?Nu1q6E}5YDKk+It4O23EbhEN@}{60CbgE%L=n)&=NIAi)"
    "eo!(a)(H)N$a=`CzBFl_g4RC5`eF(xEE!?s{n5AL2|gt9VkVBfJ1k{v7EViA0jP30zf}_6j?Vt;S01d1f?Il=)4sp&QT<dJo"
    "kM=wca}3rP7%=zg$CFaq0Mh<CzE;4wT7e~O*N)&V{C{Xf!$ADO}D7nTcOgiO%Kv&GY5GN9PT;D!67my#kE1ge-"
    "KAA}26l>)%JLt#sYl-tS|g;Xt=KPQk?DX_WnYFXgnf<TIis;Z*uOXVz()M%iOoWL2E;A_`F_T<~rB&oRc6)vg-"
    "*zGXE7q;?6_;Zo!k+0k~t{+#73v)^Ac(xL}+zZTjrVJBgcF^tMmd^oQ_|$&zz6(UM@V8*kV2a>ld<Q-ft~obu-"
    "~q6qlh_7q=Klpto#OKH4<NxN3a5nMLK?9q@Xl88fk;c)r25h@X_ItY!sRsZ<~qs~<h5YN_vJ4#p%_Xca8q8e<Pu<W#g)QJZY"
    "84<ugD6byp}J^JHRRbk;{R<f0Fh~BcyT?16e#!%pyJlmdY$#;XCsLKPQqVa-N&QHQ-Wn@7QhdZVR&^$f=P`Nd{+j(Vgi;`UW"
    "+e%0OKpTSD&&VKOv2m?QWVKZVc1yMWoJ$5s3%b{{(diIwdC@>>>eL8Jt~mjBA96>14Xgw?_oAx=ywR)o%4ES>@?k)*6rRjH#"
    "i8fa{nbQUc6gOp6BWJxw<SN36hwyesWi~}t_l`g}5ESJUrf0mUJr9a|%;NzBJdhxxmMgR{JPV!xOi{AxK@Q$0!HRUpM0q!I_"
    "g{{vf0%L3jPR_;rpf|y8|NSq7MpN0Tn`Bq=3*m;9(2QWQARfGduZFkV055>2#93g++t{)H>uLY%w<y;x@-"
    "<SDAHr|u@9?ycU1%T-"
    "hxtznuYghF#e8B_AnLwgj`PK}(BFsPt8q@e1n>V6OqC=ahVNS=&K1Xi$2Nq!O(QaJyGMi>V0k%(IN=EVlk@XmBFiF`BHv-"
    "w3Y^2eXAi*@H(=ATKbWJ;IHo#dGxzDabX{7b&r?IF%rI?t@)wa1wnOv5g4p0gd@DW<nzt;T4YwezUV|I#<UYaYJ(fSqvqDK>"
    "kg!+yDrA7qbur|z1Yh^Tu&00X`2YEl^nj8bQe~cU5x6Rc+D4tLo>dV@qNdP5=QUa{q4(D}>kq){(*aqvG6oovjQPMBtBe)K0"
    "%M9X&}eOxGg2FfaT!{vsh(WF16@==d#nyqqv~e3_J4n+$#E&av`SRPKEgFV3qK0_b}i794E^)(k4;@>1~ZwMJM;)TGkuBbNj"
    "cO$vJPx@1R)Wl!jFUB@BwhWud#jLJPolNn23Evub|t|8EBvXpo`kvp-"
    "4;q3ZGi&C~SdT$}F}Omx_16^!}ZAr}S1zF4vOBK?8l2Qz>=9^7bnqlqe+eKy|%(N9D9a;PtDuJ1}#0y^h{jpQCTn&%osG^dE"
    "XMBhL7#e}F$at8dk(>Yc#`bp0_Ha7!&7x@d@+PCXCCgep_u-WN*=(73!fP<YOl=Ql($NA7boxQZOYZD-rE9%R%Y=%4%a7&;?"
    ";o$5zLsRJ<Yd!je-"
    "F`PG4Ja`)KiD$=2V2f2i%k{8ASoH6YOr1ji^FC{EyCW_5n|ylVA7LltQ4X<_xLSM&c2`jv3LAbeCCD|w?Dos=<#=$n!O9lpk"
    "s?6WwgZzr2`rfo`gWYQTYIF1^c4R=856-97Qn|GAdDgKJvH^*FzI_>&Iwvg&45|QgKxZ6ra-"
    "2hms`kRq=6D44HGf37j#f{et)E7<OjEv>i{lvo1M&-"
    "Vw16(m?n(O9HLv&61|IRKn18dWM*<7k&WmU>J>~DT!puQG$!!d*cR}iu2@wpJ7!{W|I51_&3%u|;~Almuo9>_jo2Js-"
    "c^y4ihw7qmF`OtxNHwFg<CSE<O2Sgt{j04JAZ$cWQlrN4QiQykp^mufR=7+pR};9=?Qu|VB#!#2KWl-dPsk#T?C&PqczkrYQ"
    "NP3a2xs556U8?yz)t&Drb_90kb|8+lX(4w!%Zc27f$KEkc3g4(0N3-"
    "`P!UYc|GSW5zJ~nRoOIx+wh?*f9sVUt97g(TP|YTKV_CshEs6$Fst`|Nc6YMZi-"
    "3{yLKk|4mBG;#htUByT?;DjG6mfVe|^E5_h+7$xn64f}E>d7!*rz9Tcxmra!kK$4G@2>4NJb%uIKeF;~c4jiee))Qu$tt|(("
    "+N^ESHiGZWh41OE)dlJ@wGZkM@Qd22r{0CHS~(?|vI1J{Bjj{)X{T6BJSS8Gqc6uFjns_rkqf{VWjNyRuiVYeeq>exI||Gmx"
    "(%e%eyS;jQ*+5Q<YMA-"
    "=zOqJ@Hf5_AA{Ehb|j!{PyNTwd;RyRyOoRa$N9{{P{>(UEG71bhJ6X9Pyw!NBkY)$^U1B`>GB~U3k}Gk1sL!i<+&om%#Gj`E"
    ">icZS77d6K+%e3YrYoMT%apfOQyY2FR9zXDmnpi80r&cozfY4_?5g6zKY4@W&fkSvw)WBOxHBB?e}d}bq>MZA-GF|1eXB8J!"
    "o)u4{pKTCAhm=aCdiicjl!!>&~4uckb;@N9Z2*UPX?O<b3<H=P5gZLV;V@x<PPqdhkUyccoLpVa|SgC`eg?FZ!!*RCKjYwv@"
    "@_3DHMn5*K-Io{Vo}W!OIY%6e=zH)ENnv41)mC9!=><DPy1yLPnR^}pFbgY2l-uQ9xa-cs+emjb(Dg#U~G%1?@|+B2{ya5i8"
    "Czr^I~iON14d<A1D7HS=u5ZV;F6nY<uz})#dqD(|hOzxHuZ6n&D)|<hdDn}FrQ^kphhK#NW4Gq-"
    "@r3t+Zt_^kwW)9v9Oa^1T@W=bP{1aXiFPb+HRxsAd>^!&E+1>50Y#q7ntqLejZIbO}I!vmOsO2YoJkP_=u_o*`bqTThni<ST"
    "#x`R(y7y}%o?#ic5$|$+!vC;u%iEis#_oAc>L%Vo@46T17xg>%v#~j&22upd!dGSl_JJZIkn1{_U@L-Wg71Q{u%}9e>V-"
    "On2870jW`yR4mcSvFh8Biq;c5&Hbq+Pa_cMh2(8J&kR7gEswU>c4An~+;YyNP!?JYP#GH<I}#=Yt^MI9dv6Gk%ofm*8Cs4VK"
    "0T#4MKLA0Yq5%Gr4<VE=%Sl>IEfJ9hh%zS24^O!LMv$>p+(THh$(653Wm;GIIk;WeG<Zx%XPuz@NQ*SzKA)22O1kn{cYM=kq"
    "j|k)l)WF=HA2<?t0e;Se{%a8I8XO*+5nLMF7~C1$kL(`~9)wG54XzCSjNRQU*a(%IG3dhaHV1|Vs)4BPf;k%a@%&@h`>DJmZ"
    "Yx*1Go38XMSG^*+|FrhsN><Pl8U3Q$mz1Sj3-ZuA;|4ZL|cMCVtts&Qj+-"
    "ARI|9r%}em0K1OY1H$|AG&gnb;0hZdMQaFd4>~2qYtNYqb?v?Ypd9%^iPrQ(y&98#qp6T!L?}49_V}@4=v;;$s0UfRYBkm0B"
    "4;;d|Kd=k2t%OaD#novB<H;F_6L^POndf)*3;Vu*${X#K^@O*<ZG<Xb1t)lHPq7==+2906)FjnFr3X!Ik-cRhNwI^vh%DkBp"
    "U4aI2Z)xkv?Q@L%PeDh=1q9PP@^$eDpS}DZtF*X135NOJM22nHiyDcTDg<mo$fu?#zZOSwf81^8@zMg8!rGF%;%Q}lXdX>q2"
    "DK=3g&?#7a@Cd{ONGI!MHlj{HmC}X%ORc@0hm;GqED-_p!U$Z4ZXJ?@V!up<~C|CG6NRf^Bfynkub&FL%k|va*aXZ;0ulmWU"
    "%x@&P;tzk*8ESt^pynu%zA^R}_x7zyhuW8^dvfHj`#7k(2b|Lr&}<J*gEil3;fGtW8ZymjKa1>CxBFL#=|-"
    "aUqE5X}pCiM>o-KCdL=sOi<k#A}4Jp;yPNj{Q>9%jKo^VtS@`-"
    "#zNCbVtH^in;OKr_N@lk5j~<&Stx{oyfkTR;WR$4*FH7i*kwVE=$Q+@}^iUT3{kS=S%qy;Kx0zA$tldh+$1Mi-"
    "D6rI^S@kIik&NBr>G&O276`MEjqQva*}9?CPkw!}eP{u9FKpvW3&nndmHWwmL_gi_Sggg%ia!UE$j9$HR8HYq;;7C(aG$q_Y"
    "EmZ=BQJspAxM5;`C36ZRaty<GtNbuVUc33!i*UR@_g%EmIk{6anuo5fHVL1OWMFXOG@1Rr1P_BA_5H4+UoIU6?aabq6(ww_T"
    "0RuIP^=-exMIrg*MrCQs!?0n8(=dh#Pf^H{wse9A?!Yl4|$M(5~zWl~-"
    "hYCF7(?Iq>19aog!1F)?%%aZ0Il&Wfg;b#mp`M`yq0=EfB3(osP{zK9D3Pfnzl&@iIR;#@GxAjA)yO-M_abjcUWz;txjAxnW"
    "Iymn&PV}roET9lA`r1N)I1a!S{*DIyaEq=;<xngdsSe5>D|>%eJ6o))*g)b->OBb7JPoYY$4;wtzbtb7Gp-"
    ";WbIir){@S#W{2M~ps!I88GR12n4$O4>*xjaBs%*qa=To`LDXNlKcTuDub|fv9d*fb(T6SkY5q|^8ummraMh~7^?(!1iT&|Y"
    "a9!{^$SPB)TBtW@;e3e0km^JXidYhHIN||#@{7onky+t7`6Kg1<^o+Nh?HQdqY(=udSWNXiMSk^5~>(th_!m~Ltq^K59|B_{"
    "x0upZ;hMMU4t!@+PPy-wX4`6`+(}DvZ?!Wk}M&gi^<{}OsRpOi}kD^TSKo~7tAWK+l{cj%0_CK-UWTDK2`65hztLhmAqVi;T"
    "&{wBi`eP_ZzPhcI_q4^S{Denc^St-}xy5-"
    "+`(Y1<nNYVA^1XU^nFW5bP*!r~pi6OlW)PVJHUpw?;%4<atrVRz!V1;#$P5h?^0YL0LN^mVu@^M3j$69T6pBFX*#O$PR4_wu"
    "19-"
    "3)Bw0#}tblzSnUEoPH5<o7}l=Pq%B>vFwxZ+(PPuTnaOga;^AYaIp~k_A*HM3MJ%&*~v^~UN9CJoxoB_FpY2Mzv#2|0eZ9lX"
    "Ww2|MV;49LwAk)#?6GeGSNHaMfJb*Yrw(R`M2P{c>+HKMuMDgA;VdalOMrUhl0<8F%fZ-"
    "(CE;{(B)9Hh}a;fA|R*+AgT@#og+GdsTxI8!`ITGdY^>$geHX=hcbuWfTvmnlLk)&x&#siw)z!O$DO?BUT<{wL`;EL*t!#t+"
    "nDw#cu)!S@dnu(wY*=n7YW2pUXMrNgP6t=V@i!O^O&!Vz2V1j^Mj=fu<|aj^6>w5O1)D*IKJD(Jpe2ESkd#n^Pco``1Spf{$"
    "_A<2ocu<8LSGN4`{(;!D7K?!4bh#!An6alsfb+`1hyKywKLraahCS(3?=yi0BbfBi_QAu7!@kC8mVBg(`)<3`Gwefc;bq27?"
    "DsF=+y)uzO?p%e}(haksjA4bv;HV>)~70oX;heGv1xh%(eh*;*z7DgOw|Jq4=|@|i3a%SlpO^RR)Gc^TR5X;d+?Vn#(ZuIjt"
    ">MgPN0o~S71Wgd4JYTCvoY30oTNqzACMpAS9BmQeYexM+-"
    "JT$N@a3b(J5Hpx7SUcD^I3MKnAjm=qLs>&bFvC7Ry4f7@H^)C~hsuY(38fFk2)zrQ25t2Teiuv-"
    "yd9Vus2_+QI07d~<sSsKF>j)q8Z)XgGJD-#0K?4$=UcBjtDGQ=m9i;z?nf`k3@_-#<MU-KH7i1LSZmB$W*qaeu^Hai#3*K@H"
    "v-"
    "r{7g5iD&we?j@;G;$3hoT|3M`?p*Vdcq9rRv%2|z#1{L!fFi@p{}gsAHU`huSJ2Ob5yU<S<WhH%4C!P&v(!Oh^ueZd2`?F??"
    "h=QF{TopD|A2jd6d1P%ly1sVpv#3WvV%8BhC@Y;B>y^XNjhfX&qnRDM>ZTGYb+b-"
    "&OA{Zl~x+bT|YSNc`MOX2qILCYPgnSi@zBKvT+H5v7lbUagJ;oG}az!Jrkq{f`p?>o3-"
    "nX69LwhpzQ&o4YyWf51CiP0Awx_~@?|F`&9=UFf`d;ZD^Pi!@vw{iR28M&2w<6;=0#5@U0%nj0B~BWQ9()zJiwU<gup}@l&^"
    "}NeahidXnD{?nGCc6+cr`o+>{tgqJKf3Q+_IP0UEzBn`?8v+TB__SirOlB$$avySOLS0Cl2!VJSK9Rj+H{RTg*mg3iE?;(3o"
    "X(H)<G#j8ukaynz|~V-!(bt+8u6`<+O)l-tdn4`O=b#>Jla-un^x-"
    "tJw+B#Yzc@vEcr#v}Fv{x$!lZv_H@c%c3?fpmfN*e)po2?CJ;7I^L7@DJi|jm0)E=co3gqJGCC(uCe+cZ^%yedo*oQQg6Gs&"
    "8kvIi~SU)k5V~L>-c&z>cxyX)#Ka5|&uQ>vGO#v81dp$!Tpc8<@$!7aybT2`?xLtB*kM-uX=|byj|D-?htvl#V)4-"
    "DIG>rtVO85psUdC1Az;UTqk|1aBpr;i~t-"
    "GyMR}COPt!$<OL%!JldUq^MU1@!j`Md7Ci}`hY9*dNI6v?mD+O{)@uhjp>x$xn%c+*ShviwN4FCRaI*BPVNCyRhLQSeKB7&7"
    "AeFvK8_dRPuWi_#Bz{y)-"
    "toE8Q*+~N}g_XGioB*bVdv#y7AzjBFFyn6e#S39drsfjh&&+Vr=Pq4snyh7izkl!M*d{Ey(|M_o*Az<DTz*;l=Ud;f#a0Jdb"
    "+s-"
    "3RUkcdxtLo#1wNYq?*!vE66RZfC4h+ezWvvuE4YY{x#VW~r{Kf=Z>Ls}pjL>>!KCNO?^x6wNWAUh);Z3A*+mYtG)#BqXji9W"
    "yy#-o=y}XS4%j6hI{hk=uK}3n!ltanu^++Qq=O6YLH4Mf-yt6JA=%spoXYRhWwFu+iBAb2#r@b#6I#F!Sy>H=WDQ893y2XQe"
    "aK8Rm3CgoO|z#r)l953_6AU)nF#TGdwNRWa3Tc~UNx13(lxr3d?2Bl?R9=-"
    "4}aF>k@Y<hR*)_7yusb#QV&GdsHWq_F_}*Z?y*D|Rk7UjA-Y@N0$h2suv@Ra|vJHg>C<D!LuRPHTT{e{0vWo7x@i-"
    "eBEP_IP_TC~z7aVxm399%}c&cN*JO?IPGPvF&K~HQ3!GL|I(LR(IrbxNJRHRHgwr-"
    "52}BTx{6tA}jd#3L@<ait_nMHi{KzujycVz&dJHM`q6$%Z))sL)dM4Bd$R~%vbdzziYJr`6$Mlix;ARY!9AYCy&Zo@{MFFQY"
    "BJpU~aipKJ|?%3`!`Z3Ltmc)R!u;iopDNAuq|@a*_NAq*PocmT$yfF%x-"
    "gAu5X8A|WQy9ln>(<NbIYo)<)Mhiza3S$S~9SvrKKqFt;(*tI8(sYVy<p6nnC6Omrl59*ur#s3j)C9;F{6kFstmCPQ3T8s}`"
    "8|Z9u?mIEvLSbv)>%MT~!AV<tle}HtBQFx%T;Ct!ukz3N(J^t01)6~*R|n1pqF{&S57rM3#9qA;v_siLwL<+ub3)rfr$V<w&"
    "qMD*Q6k=jo`r6OPJl0`hPs5xg_4Gzg2LJc)4_m-"
    "1Tuj!8v5_NULFBE#&S<MWAO6?oFk}>BDQ9)Q_XSRPROn@g*+<Si5OxzFT@YAysSLQXRSADm=W;XMMhVnEX=?*?(6&Yh5E4nH"
    "n+BFU~{LHvkj9slUol{XN!B^jlk?|=neDMcvn1%>H3}D5w5TU?98!UN(EX3Mg*1zj=>3o!EC{rzjD>XAP>cdCFKv50$EiCF_"
    "r^k<p?DSiO_@KuHd9#(_mKk&xSy&K+?c5?4(G4DR$cdx19R~_S@FU>Ab~E=xpZ%Ppwc*R1$SY_K{iSRWT5JaR9k~%)V!BNDb"
    "?>*~QFkn&uJA<PL~8EB4PT{j9$Ef2`zuYJ#1|nT{N%09g#gez*ZI%I?+j`gu#dliqtTkzdGf<p1O^^H2D%{1`CcN+5<Y$nwd"
    "+t3aG!zF-{~!}Q?#;9+F?QSc3XSOXis3qA>61zoKOjt;gA774}*-"
    "hx#%!#2Kz|5{f6oY%p#y(uuh{V?zHP8@i_47;A44BKcXcq*nkB74Y;@`@NNGK%Av%kMCidy+=hb#tIuzzmvK(7OZS^TjZemG"
    "M+R^>_4bT-6zMJpl7F<Q8!|y0hHFV5vl?>6YGDZzF7<_$mF8esh1AzZ@*})c3$fB?65C{Q`49kq-"
    "lQFm<pHEU5)Jaxh48LU3Ymd~jrNK(G_)y%ZSJ3EqKC4G5GA#0Z=~cjWUQdZWE;-ch%K`^K5#eD9=jUfJtGkA-Xj!ySwXM%6Z"
    "WL2`Lk^o183=goOE-"
    "j4MrEv*OUNV9|)&%AGJF~%Bgu!C}jP3Z64K=D)$JGC<sJ0q@J+U@Gj!xsG*abd9g2yc~l+I#24_H+By!VI+*S$^W%fs}#5px"
    "^!==WVd0C-5W}8B7STOBzfRj1vq5&EV6(xxkjdlt9NoX&Au+e}&)1&*0zj#=)x}xP#o}?k1;!^QH6N-"
    "i_&9(T<PI&R0z_)gEI0*N_n)<&Gk$*v}im`P#Dqq_y?P9D|LU*nDQ}Hm0F>>xS9U2Rr`#Q#Og}6wdK6&~je)2XyfU_bS*awO"
    "7h(?hW^rdq=&eVCK|*5x=hA&7S}!Jc6hlL|q_ICD1g`H82o!Y&;BL68;>4>(B{TquhVo%lb3AHJ?xX-"
    "QdvdpsF!$PWOV-9#-(g-ilZ&*-7k2*zDa@LB-Tw*<XGw--%_St_X+?ygGk|O72aXBe$awZ4&bZ9Cwz{%lH9S|M5O_-"
    "T24$$`e`Ier8v8W;+)h+szL8=>uLm=st2??@O<w*Vyat&GNQ*XT9g1?I-iUhW&T)NBIl<ZHVTo{}7%1-"
    "j5oHis+uhkS~Cw*ZR}_K7IqgAXxG-{@wn#dak$6?TN{F(dpwPch1>!>`t(P81^m9r|zn#@-"
    "d+%A+s^%DKShG60iA8UYK8DwO9vI-@0KAHH(8CpCGq05p5%*l#v-"
    "*ml(fgmp+jB>~nTbaO?`_5=b$XTLPp!81=mylo$nkm;qh=JsfF-"
    "x7gbYR(|bC*g`5Wavr~c{|(OksQXNQ3jYh_@~L;m+vH90I(g;16y9rh2c}_hm%H1r4-"
    "&xQd)Z~}<o0{DUrk00=T;oMXEKN*mAnJis0X4t2IEV~cd{a^9;slRGJBa{V+Y+q-%dg$*8^i@G-"
    "Ch8X#aLBlyB8g*g<Niiqp&a+1Uja)ZMslHn$Awya&v1vAYXK{MPlnq^QgyUU^LNA5itJu(MlwO}u(uRn$XX^g@L90bQ}(od&"
    "ut<0b(sugA6g%6V-sva5ry9;-cSs%ixuiH&~UBnQh%AdmZE5vU`*c*tk-id^S2SV~p`#<$&UVWu~UdCpj23^!UE)j-"
    "Orv4u3_pJk?uvZGSi3$yH__Deg`$>fy8ROt>HSO@|>>pXL~8y_`U$Sv=F?>2MWVaD}zf5h1Xk+pUky46q_IbjkuVm#@ra)vv"
    "NoUa`Z_Vcsd5c}p5_DyG1No7(34!;hRRR>#^$P;3ks4vorr+gW2$`kWrtSyVqQj;XsJhQSHJ3OOi!1(H-"
    "j<XsG4EYaDssHY1Db~qv)k1Y&#lZHjWVf^jfP+`t2ko0M1m8*GWCih;b80#bo#r5g4sd{uPCKV1BCF+mhwo)^5;@9wVV|+r+"
    "2ias=+gN16SYD82*M1g$MT3=A_vI^vVe>uUyA*Rw3R3zY;l%P=k<6}^z2BMn;i(>d*08?VMZ}efu#n7dp4($*l>*Z`rY4|lX"
    "vnrVxYVs<Kkzmhj}s{Q{{lVs$ME)e_<!JGupZBZ|o9w8T&iC0?zN?3&rgGaP>5HTwB_2)HT%XLN!!1#(yD>dL%c)dum|zCY4"
    ";?69-^<gG58b85gFvk5Ax@d3MzBZq|=|%^uO-beDC&tYkXo31f-T-"
    ">4sU+c>{k!O=g=3Vfa(yTOooWkYO=S#pCsEU(B%@;w~MRWVdtl@RQg6t_h9I0n9E!s_nG({hJg2wQI_E6B`J!D3g6p`s0}r="
    "UnFT=ATr;%i~=?fG{+9k=*-"
    "wwQHeMVZGABi2N;oz>TjVIDOmf*HTVB>uQ}p6D0B$s0h*QU35F70bu>@Ytf1Xo<W`!!_879Gw&w#dUF8+!Ob4yDhGX3*xxgB"
    "Q_#?6GcCGdIga~e1Qxe;*0oL-"
    "V4219@dkLEB=(7WNYEG9aveGmYJ}h`LsRFP2Z5Igj>nYEttb4j5LNY9)T9O>dW+LFoIrs+dm=N|MU2nj%OBr>hF1HKA4Z^Gh"
    "lCv;HiuG0zL;lIF1j+HfhCc@e(`>kIkd<i)=ev!ltmntUasCO0yg+A>-"
    "^ZJweyd(X<Wy7M>TK9wn1V4I;@;<_4n*IPr;oTwkeA)cfeI^tyU^y|A83Pyb&=yT^J+Pw~X4x*_U`%4xT==h`Q2%}L>u#$=i"
    "3Y;mq*%cjIEZRQShmxCgoxk2pMZ?Rnld-LFf*SsixOzhK=@U~w5B!9Jk)PL*;0$BqUVGN@KO9DFrN5PDj1D9ZkhXR`dbK!YS"
    "0)+yx0=N7{eltHgte~Hl%G=}CbeVey|JQm>YUi1~*6wP51>@hWI$=uRkmF=w`CLp8xx@)vq2uf%S!JcP_M1J;Z_QZdJ!7je9"
    ";RE>$Q>r-zdtLh<uldCzG^3ODmXtn3!J0QE4Xh?Y>=+7-"
    "%aj$Y}PNlEM6I~bAN9pc;U47*kgVIKbv0)CfoyFxY0iYYv6&naKjvduLA|alwSq11d<0rfe-#Ae}g~Luj8llUwSLBkK-ZMrm"
    "l3?JH0Wt6NT?p?g77b>|<(_DyKZP3x=B>7BmQ3_W;=OI6F<&T3=en%|T{WGr9TJIBG1!&TVCsH*#PL{UcR4RGw9B?c;WYQye"
    ">F8hGL^m^mFhp}9NMUFhy}@3@wiz{~Ab@LG5Sy&2wm@0fSji{?l8X+VZG;S8hwg}+kdeK7Ph#C{(iANRNVbNxa758&jWf7P1"
    "{gHGa|1(&9E4})DwIq{vxaG?HnIn3^xY5{CMgL)$8%Gxppyr3O;Y7_sK?`4O{ax0Z}#2jE&F;kfDjT6Q)cu)rrM*feltoR3y"
    "wepo3VBfNnI+bw6=R1eM4?)mFIkzPuUI2Ey26l|$r3X9K_S$<x!OiQugQ)GdUJx-C@GJXG5OqH|>_`ywaDO1O-"
    "V#@$FnmJzH@r1oU-U!(wl~1d;ofuxf;AlHn!OUfSH_NK-%~49S5*MUw^#lszml&p*QyFj%;9<XI<}q6wGvu;%pcA2@PfC-"
    "@o==AjGFMEbiawE*2xcQpnVNBUC!y^%y51IGZOG#KDUP3$sOe`LCja&H?aOBUQRIn_g-"
    "6X062J6IO>=1;gBECPlDb|<|p!F`K}+`e}uZ<=uLvbm-OO$_uXY~EB8zHnlr-"
    "5?Yy*i*%R#+=vUvqqLzTH3SncNl;g3bBIIFA@Eqb69|WG7!IqM7R><09c7)-"
    "^0Z$!7C67XGYy9SDqeS^mPEtASN%mzs;N*d8|LDvFCth|wI5FG|Ao@Cpdbm3WPIv^K@XDoLEHABBz^jCA?21V?&YSN2?9IV#"
    "x;Ne%;&p>PmG^RaalQBM33smB0auQ=yPR$y(QBZx)?llI_H(rxywXVJP(&S-"
    "6H&zpv5%*TD%itYcmr<mK5RVcZRyrRvyqwC^vv7F4p`7&qoq;F$cLTu&uo)sa<0m54+kH<N1h8fwZX>|ot3EWn}|E$Cc_LX2"
    "`g;r_JR%1cGtlTFToDq!-"
    "{RsN40vM^bA<f9rv`m4N(quo47^X1nvuGn={Dy78Sh5?qcV)Lt!tNtXiugzk0zSSy3jC*To!=RZ?-"
    "0597J`IT&AO(#X1Jjx{ToY0RkRX=9Z!#^?^FDrIB`KmN1(lgQ%gg34^SvZva=*w^i7PAuf380fbh%zu)zIQ%S=E6!slx*G)h"
    "XK@R<-"
    "@27?4eGk}Py;pG3aEuVm_{*O&AsjHbLL_mRCCffQQ>++>{2$f539MVud0ol2Gu>eO^ybi<&aFC1c!VtlA(%c@JgKUc`OsFK#"
    "Exh%`RphGX&$?ZcI0RG@4-|e`TaHB8}gN88(PlvZp$wJUfS71^aoZJ=@-"
    "3AHu$RW*bhxN$8}<tSN(<Z;AX5bVfSkoypD=+{U9b`=k4tBErImF~WIepR$+3Dr(s2?00G#yx?1vR@v%-+zkTlE-"
    "Pc_P<bA<*Hsi20eHb=UX4fcJ*)+b8g`)h*go;hSH=NjE?Bt<s`zUdUkt-Eeos!yA{xmTvasr=W~=S$yn3okI}#qA6(&&5{vO"
    "@;BkF#NJrB{WwKv+E?M>J!tL(+_#j%L5y<G>!kkO8?U#g?nGCfoo6<^%}V^5Mj<o7baOe8gVNvs#6L=%x;M2Z`H1@FcSae-"
    "L7u~cj`ePz8edzhKR(|A5&ZDf=-av4bt--u>B{6om`7k*jPlndlp`A&vZ3YAk8Q<c>Zs-qg9#;IADs%zC2^^4ktsk2M%P@C0"
    "iwMflSBaz1zs*1{|l3~Bxlv~3!n@zg%g*Y#^iCLn*Xe3IA)Iy+ow}CsG@UOVbFR)pxAxj*7kExZI$Hh(E+-"
    "J;2zt#+I*%+XxC;Dam@E^#@YuOoIN30PKgd>y7T(T5qXlvO^4nwAXmW$;|xfWU5h;yA>h0lM+l>G@gY$mI~VpD`4_1P_^!hg"
    "OM*+oJ`_=KP48^O}Od41$F3D@`;wv_c@6<JdDkS?M1DW$cn)+RBxVGcJk3L7clwXgNt`U!o9zCxe<r&z&TN_by>j8l<T6cIH"
    "<3(*~{H(E><GsMqgu9%0(Ity`)h1>lo+KPIjtjL2&E5v=im(N6W&3RQ`n5XA4;j(wxVYZTuWgS^%mKmmZhi<0BXmy%|UL^y_"
    "Yxv$WqXni?{P1hM_Uo(lIr><=pWaDt`X@V3e43Q~%wDo&$W1lWVF#F8e?El&gbgy34@6vDd24LWN{B5pkH<}ZhwXvEPGo}+T"
    "|HKY<zdMY;Tw9H{zB)_e#mD58kasNJIOFoj%cK>xxy%i+P$YA)R*X^^&W_^rv9y7K+mS9`O}T>e;>_BO?s4uSWd)Hn>E5jZO"
    "vNY&qk~cvR0Dig}Z*iG<F+*Ydc*@XVX#iN7{<kq{V4Ant*cpgd8WU$ym~sd`ps%*VY!RjpdsqjOQ@-"
    "5qbx`nqElHs3+1Rb*@LzpJ{isD4)o&%^FFbk_0pdEre)_)57#?nuR8(F{nYGlAGilIY_pU<zyxqNq!_P;j+a@77~XT<hHfXn"
    "rHR4s#qzk8|DP#8qB?ho?TCf7+-"
    "2Pw3FI?ZL79gTcpkYJEEOr4WfnkAW>ajkl8Ucx59a2+Ig@KyW5koLC)AOY}ZNU6m)7h?VVxH9Qf}k=YgZSk!~tCuUiHT(FQg"
    "%8Z@=a{RK9B&3)>cpv25xF|P)kxGPL{5J<YG*9J^o)JyGA?*a^?HEiP{T&pH{MLJjQ6?R{{A~xC!{0sxIg+t-"
    "jY8DB<ioUXVhi(v@(i>J~D~h$s>=S;x;Dd46*knvGdV;4){^ouAUSv?4lmpvr3u51BpR-"
    "@tK76|%D4{j@VVbiFTy)WS>KJb5SB5I*)`tIgcKgE|X1Z(KJ?<Izw)+eu8Qs&o5AF+mcGBI9@AU+2rE%Xno4_5Joj2f=d3G;"
    "En%36s6WHc$)YnR=V{(N2PWo~`rrwvZ`KJ5<dqR#{MXe|1e6uSyQ9?N1Ss49HV*n;s<$r=M?uqyyx(_OwT^D4qz}{ou05^UC"
    "YAS*(w+1&(c9uFjoRiKic)x|16T*daxrN=bZgsb@+XYlS0p_q2aj$pRx+~my?nGRPmTq}BvunFooh42iCkwoG6$tVNyPzG*e"
    "g;~eq?)O(z*cAF3|SYO>b95(FOXsdFU^m#vt+ZC-MV5<Hd~lqV?IBF&#yyndmBxSivJ`_JrIe&3eoJ35%;s_*gNb?_G{F2QY"
    "WWV+NlFp?(a;11+R1Vpt`Svmfs<67fk#y+XdXx$YE{pa(z^LHPn25T#p#;d*?jdVt`W_#Caq9t}O-"
    "Z1oj7Y0u0heRaNPf1_zod8_9Iwj@8)6X~k6-Un;(YZ6-fki9pH&&6;L<lbJV-oyKA~UuUD9@$K(Gj?YAFH4T)Q9Io94WVpcI"
    "X`i>B+5~=(#>tDQYk-"
    "0~BkobC@A=LOXQQ+8Kc0{N!O>mIHQng$8|OZv+=GmcLQYHLioLS8;TjgU1NI|z5G2`K)r1*%>K3SEh^#JC$){o+XgRNV%a`!"
    "#JR0xICXoRavsRjI%%bqym*B@$##EyZ%%GA{@OR?mV<M{Rs`jbqb_#TIU0B*kdoH^95DfSU>f1)-"
    "$(#%@^KYDzPI;%gQ{QRjbanbTgE7}e;5N|di5Tm`^0GT|ohZ&(uyo(>{W4ckJws5vrBo_-"
    "?KQC1C}j03^y^hIA1snfL=&5MJD!a12UWEt4XnE`zDi~~(=;z(LQOLU8Lf<JMiC>+?`Q=-"
    "ie)kfDs8>GhNxrN8Q=nyP=%fB{`P2lhP?<Tu+83QAH@{EY~M!q-`ToD9f6ZMI%d&*)WjZpsXfN-"
    "V3&sh5&JZ#x~a+wH_+7$xm`|&167q-LC&|t1~CNvnjAd28kCZm-"
    ")6&Dd{%^fW&L8dHM7IzZ^8Ix7=00IRiluR@gKYw?teZKiK6m|OsLAM&T70`s&=Z=>b82N4BJKgiS0CYW;>Ui57k);SE8m}-"
    ")>|#!TAI1r;1$?-kur;6b1R*s-~#+s<?`y?#j)Gvaf6`OUSg+kq^Z_@MaHD3Edh+9OM&t9i9TQPG!Z}Wf~-"
    "&HQp>?`sRIO2lCp>XkdJ2<b~aSVNm0bAcZ~rrf48n$m`Nl2~=kFjVh;Vsm9nFUD11k)NnOMO~xKsq?W^e)~YpXC93sjH4zot"
    "6|Phc))YrY!PH%bC@WwVh2(p2P3%JD4iU{oY3v&zZt~51IIqXEasxH|6D!8vgSJju=gbCXT=Pcwp5zYUM>8`RaSU#}(eM0$<"
    "d}_@5{JYWvaoC*yTNWI%eiv7Tn~@iB@f7B^1QqzZ_E4gA<ld9mb@%a$$jX`1#%orsUb3%Ml$r~YB54|6m>*#kwL^jHm~v>d^"
    "YccjD7`&f5^765v&GF#%|F`G#4FYO)yg<*2S=(2I$o<jYz{Xo`oOt+VLlF@;bJGe~FBY5zE95aYUR$mhOtD;+@bWl?pxR;bt"
    "Q;O}>F2UcxonAZ8<rEkzk*k&4^=DBr~Af|WY*TJVK5+~d#KakdPuP#>P)vukt_2s$l2MlxF^&FiS(W+123@V!_175#|51%@z"
    "PAN40%!BhHxRpn#&27a7h=TCVwRAW%Y5(z|NkpyQ#5m!WFWEtWWzr|1REr@S0Z^lc&^x}XCU$blMAX~$xvHq+%`;KK}G1)76"
    "oGzw)X%(81J_AKpBgf2F#t2wY5@hrid~c;b4TjK5Z=*NRtNsNJ^n%=?-"
    "?4FQFT2a4bDzh>?nsM>GT@emC+G2b1n2x6yT?wk&1`l!wi>JyoG3NoBkU=?KzAaSBWVX(85R)(zPF!DA&p6Ta>Z(FPBiiux^"
    "YThuTR!{>&^A*@V)$c7Cn_7|1UJYC{cVuX-~SFKBpc_$kMQkEDO$z_$UdB#cURZ-J>VzMmm>{r-"
    "NxX+LYFyCDEHHXoyCmcgPX4l8hsrNM+cNO)gn;tr}J|Gq-U=U#$1h8|!8CoO%j9hOYEz`U~yee|m51zxrrs6~WK`h<G$HO-"
    ";X~X=pN7x<{kahvWj{+DX=tg~;GA(i6T{i<BfeNfM&SbL*_N!J25bw@O-"
    "Zth44Y<D5P~uL!S=rR(}*?UHsx+of&LmTB{}>7Pur|M}=?erv6=?pcKRI3*nRz4gL+U|qA$SO=|b)=F!RHP-"
    "59wY6$nC9Et~Y%7{|+1z0MWR^7(813{l$mJz%ueMT~sg2h9Ydy5~T63+TR{N8T_P>3Fl3|<q&Dv%wvooBoliAvAXjV20ffIw"
    "~6Jw(>OBebcZJPF@)=I0TmDLJqd9<urIxVG^M2r6$qMc?nr9RInZi)(WHnyarGO4oQ*nXg&Rbb^y>RI@H<P>&xFmpxlQfqks"
    "An@QcSn4u+oxKI#un!D<)IM&Xv`>R1&xKj?vHjA1gY%{R5TEY{Lk<RGWwM!lUmXUCj8H9AX_Z=8>LS>spR6bo$p>PEXeTm>d"
    "we|4#dokHWVMyiI&Y3Mn}i=Pcw!te)*6$;##iZgW2wrb1sEZd`d;-_Gt~xlMBPv?6#)k(u`_}Qi-CM=+70a%c6+-"
    "k%)FmH5U~smpF{A`5PJk@dbB;t{s}hF2`pLG&T5D32Wqn#3l6QV3aJz@_<M2>u5k}p34~?HBVvkZh@JeH&xZq<d>ETUMp{8@"
    "i`m_*V5T$;^P2GsNMp3o-"
    "DqS~_#MeHr6?f}%b2Pd@;nF;uT}fi1@%C^R}3*H1OaD3)E}QeR2CVpVpm7>AI}<gHGEbz{CN$0RL(96mQHE=_6v1X%~xGO-"
    "8of4MM2C5<RZ9UBUwl$0ErwFlSE^Y4Gy%OcjuY-"
    "1=g7LCmpPJ<~*|z>iusnzY46;A7)U)DDgXUat=`%*WQD*)Ks0+FvPqHW^i0xR`-"
    "$VXf}l%M8FT?*@=+zq&Sn{qxg0lJ2q}{?3l==vZLEi)kXY!b3oPA;O;^_mZ#+=xIu4FXknQQS-mXQilL&WNH3y_-Jp=-"
    "T<43~SFA3nY+W>mm}QXJXy$oz@^oW}(axxCl)@hV{pUzxky9>~&t!b{m8z(kfb$2d31I%EaKY_rFFNpqI-|}Z?-"
    "$g0byl6i)i?}WKZsh`4fk1td`^HlHi6NmR;D_G9vu&I{y~<KnPen#dPb}fqeL@NSi}?$z-"
    "Ik;Dem&UtUXgK2gzh@Fq@hg!>^p*X3Ruh+Zr{E;zo|&@Jxii^Bx>-%C0cAyOP39(<APZsuFsyk!qpZp$ogI9;zp9-"
    "BG6<;YQ72v5i$jRR_5&qY7f~#l<YTEqBVPvW+Ywv&)21$j9QOST81v?#O8#Fy{-"
    "tmrv%+c^*#qKGv6IXGbVt%Nk)8HXZXW>~<QaQzJ~Lj~*1?@QgohS1ji1MOxWHPLQkNHs|3x&*XclE2flkm8X2%93|0@I_&PP"
    "d@Y~LNAjjTClA7e=D?a-"
    "%d#+9OI{cIVM0?yU(r;QL!ZVHANU2n9?ad87vx{?J8UKE%yP2FbPzpkoiyv1v60uU#ss4?vRc^4Y9vCW(P2V=>~_q?i;8VRm"
    "#HvUDx>FG%1)T4y|Fz8;Oq~3{ZV$u*V^E!G()Y{l~v`pvH&VJzU0W|5wTeG$J8x@T&577c*C#oU6{W^kkQhhYr-"
    "$HRUqjKECD=d0;qDZHPK9K-ZqvS!;B{3XJN-PY~#ItPd~38{8Ko2Cp*Fmie6%l*cvvztKt@%?;g%O*xFac1#wCo$9E2h-"
    "C_%}IA2T@14LU<U3?8QiYl(~{d^sqb|~+_YxAN!9S`w0>>OLiMza>I2#bfTZUAxTrdLURtFrmnSZH)Isu<ag*oI*|(k~&-"
    "&H7S(=AUQ<X;?ZwonPe9;dO~cYE09NIMa)?BBe+w62bi9p+<v33Jo23gCB#_&cp<20O!lWQ^4FcxceE{`+PQ>wPRISZn(o6I"
    "Nt)=otA<NogzKR6Vo>rBC8*t`xe!>t{>3X>htvp`XIf#-uf?apm}r@d%=>U<GuqC)aG^g_xST~XANEjUoFn_VS6Tl4ZdSn*-"
    "o~IO=5#t7xn|I$O^J_h|ys8=~23hj-"
    "l=7cQhR(^emZ88j=`fy!ne!*GOT!Lq@mibM)bevXx#(ub>yxzxoS}?;hDs<FV3+p#$rQ-"
    "W$qBu#vb8WdrbeJAAz|E5tIeFA&=cdW)Wh8?K?V;k7+zV_Kf(rAaBH_sIb=pY$eGNNV!T`q|25wlpG*OZp0Zyxvu>ub0*H!E"
    "ICMarD4{`R*Qn_Ho17OcK#*v=^O7=hGF4Xf3j~g#L`FGl+Jib!l1p4XiyajRynN=u>i;9EAVPCPPUZM46YwCsD{LYXPh;y>-"
    "@zW$e_4=|8}3v+0R+U)S{4+I{Vcc3M09NjXq#>#0?djD+XzB8T9#2gomEEtyLuz-"
    "s%FE~EviLn@G>FxyllCLwU!3)U})@+YgMRmw_cy*5{yt&OdE%kVp56a9&HQ9Gz@(N=2<;eHdfQJ<{wH8;~*y{+ZeF6)4`4}W"
    "fhv#&s8GhnuZt?r2Ld#kLK*GgrDtPkc@bB8(AY-"
    "{E)rBM%6`viI1pv}?7XalsaT3fA&R#&T`Rr;6m+g8RsBbiyktP89CXt$lsHfCe9hFQwYWhOD1dBa#{Ow@IKt2SQiqBYj4XeG"
    "3KS~e|%mMUzwvH#_4{(pGJ*8d}(Inkp;Sr9$S=i|537%9to@f>27xG&;?{A$Ry;KK28u3ROzgL_ZQEAozfEMLlZG8(wp1oNB"
    "9P|?)~@bOdF!xec_?gbw&mQ!G`oj{qDWHFgTCY82)EpEem_J~zt1}v|Gs15r`BOLLF?*Xs0<3)G`+;$=>#qQ8}B(^ontZ2qD"
    "Um1st1+cx=My>EW1tc+of1ni%;lo9AnHTKaO%9jS<U&NgN$!CE9*~FN{fF`A0erRtUtNXoPM4#>&m9nFd6^$J5F6I>Qd|-"
    "{!~!uMB-ugK125+m$q?sDeh#EH86;Vbr{>Z4AvO-%*<*|8BkP&j&CFs(G0z$+!_Q2v1zOGp+ly%k<B!exXg*qe5Sj4vH-"
    "!NXkR#<pL^T^ZpNDfUKAJ8k$uV*$OraD0PE9yLUYSOI0bhTDNcV`PFxk$ck*FeyiY%aJTfE|zVFn98&CPi+o{UH3$JtEQ3><"
    "Qo4uAulHtU&j;RU}KQ;i<s=j!G$Qio&x@Q2ey6<!OzX33N?A3U|XtdE#lq0ZamYzL=nE*r@@FrPB8q#QD}jDw867T3i=nCu)"
    "e92u=D@{0_J(}U;T<tO-NJ_nJu<`sE%*ufLFmraEm<YpS%K&#XF)@s<TW*#u+8-"
    "0z2;pZi%Fd_`gc=fx#vhBY<((;V3)6?Re@MJuhLZ*Y!WtG`*%Y=_p$;7ByUlREiU4K5@pVP%4(O%RQB}HcOg@}d@y~Gc~Xy@"
    "<|yeqHIOM;_g@VD#~Tfv5~x-2W`axd*eQ_}9%Fl?jC=-"
    "7ebce}`F#DVdB&>w)CkN#=oXz+K)@>uxXKKR{5c;0oK*HEoz#W8$sD`K1*?$3`=ek*dKKLg0-"
    "4NRh?d@BEmcjryu425_G9*Z0NE<41Qv7cB|7+(VRoNlKBX<_<^l(OoE-"
    "(j~eYWN#;tB*(@>KFAxaD<hADkm>svp5mCL}k$!_S#8wK}U8JZA3FsA1+%)6ckxSauFeP<nk<fa|NHm`|`%HqJlgNPs)REzD"
    "MxdUtmR}S!Y&*<z;c%TR7ib+JWY$I$cO2txV=YW3W*T-5NLiZs(`<z4|(Rfj&ha`4?D04OW;>LtWnD&-"
    "feumcQoD`2&6(@g3w__%eKNDDMobt$-"
    "NQBahMfeRiH5WShh0Hvo3@JuAU7v)Jg=tH|jz+8N%E6t=K})FP*m+3_&>G=^(D(NF2y^u_u#cwcY5!=L^f*8lCelbD9yD~Z~"
    "yiL)v%4`<KMv+|UPPoN`jv(s!hTg9d!zBa5rtHg@2oGcZK$te8qGTlp;({YHiI?Y34(dT3j8B3}Wn+!KM8#S?8U+d@f&HB&!"
    "2)zd^zMfuLFQpg!i;XWojb!y;>QmS(oYSy1e_}r(dkw?U<z{IRoynfk8}tm_PdCy<bTS=GJJANT9HLB01v>QzSwaTEjxxjhm"
    "RaAJos0y=ZGDqIQ|}KOs-c$*KYE)|kFQ650)87MN=H&0QS3xSmvEk?N9iuQ9)>%Mj-~x*8(N1}q9tiQnu#W(F<|g-"
    "$Src5Y=OlOBkf65l83}5FRi`S7^}4P98>s$K1c5klP{@f*OP@Gzt!|t+C%N;CuId2tuACAc}${F6B8#IeMg=luG9G1R<fEbB"
    "-6-f(w}r9O;EGNNe+^fIOMf;(b{g!w0c+-t>o5CbE0tr)2Ozd2XQ+3dwBds?S!^h+p4Yo^*2j?YR4M0lXb+3Mq-"
    "g<Bqd^sN4_9F5kw<ztVh;$>okma16+54)fb*y#mZ+TwTN}qTxE7JzcxndMf8~Z8|}JwNZY6_)@H!}hH3q^p8x5$GkluI9b=a"
    "H-"
    "i&9Zu`*lPt(;a4E31_O2A{}^X*rf=JvFbG2hFwSG_yCXH@9h;SM;y+w{ZET+GK4I;%g3%udbEXN^3>6g8$Nf%Z+x%Ok;zw3+"
    "EPNi801#V${`-X`{84T1BmhmP1RcCD!6-"
    "k(#e5jcL}unazJbJ|CZtfA08_?4`$8I~ZvICQwN<fd}*!gW;^B;X)tJ(PD%cBKnCQ@SdikwkQWL$Ry$mDPHh%@Yreao@$`U8"
    "2@1dOW1hUi#1|pST+_1oP2}srgLa-S_9;v)7_*kxo_I$T)18iBbM<_zXBsz6@IPP0KF^7>d(Cb3)mR`il=~|mxZO*6tzSRQA"
    "K<wO5iKmL@E(SDDjrx<cIlcJ_)hb;JFd&8+M%?Wt-SsHj;H^4OnT!8V^Q$7c{w;{zRL?_2SU`WErVV&YDp{7&XH0BK!iZyh~"
    "pJS{@gE)T`}ZK#nun0DhSZkw|<ASI>fMrV}ZU(FnoBJARL!<~#TzKALwzta*5B{)(MJR+oXL2e7uRCM(J^vRL8QfE}bu=}3@"
    "eS(=s_^cWdWijtk?Lt~Ip+DI7w?IMTt_4-"
    "_WqCNy}&{l8!mvHj;tSJAPpX85V_|Zjl5k<V=Pxx(A??JwaF9^R+%MZLX94W}3!u6K2iHNj4Os^En!4fmYUeXJ62c1WU&=!a"
    "_16A}ISq`R5Ll&B+jP^z@_}<6g@w-`{kGu}nyXmd;1~7!bs;e`wNZyo><BR!Pz8<#~d_JGbNAljh6%4Q#&&a>vAJ|3I?|4-"
    "2$Hy|iVHx1=9KLr6-MWO1p<QWh`VCD^DPmm@4=P6}8ES4YsvC)6d>`M-"
    "ex5!$Y_^T{ntFM?#9!(_*Xd3cmlxud!;jro<K=h}o|C6SoF;$3POx>zX=heB{9N5wj3J}f=poqAEIO37r!{FInwolW+v8*@8"
    "2}ebO3qmg%?U<cRPlMlI$Qrq?}A8c>E*!AdEtG3_2eE%Yq6E=0(;1wvnT8>yTp#Lt!xn+%X(lQ6=!Ktx6kMmdW3F)-"
    "A)J_U`<+#W~Oneg~@c3tRiDb8&ZlSA`h)uRxY!Z5!1M)uhXaMeZtR9F7@lHQ4{O2^iN}3rKFE(c4V<G&g$4N`B{2w7>nJfhv"
    "_mpj`pV=XhT{N+00B6Qir}JH^?EfmP{pmNn=EsmN0S&R#eX-"
    "W<lejzE&R|{+;W^^&EO?J%JvfOI_FBeNvn}l~ke==^A8lBVA5s(&4ld{T|yT10oE<d0!yL<77MPb}}lr4XH_rkn|)5d2d~?)"
    ">*@?T2@?ZpWzrAv0dw+OEc>Ubx$|oM2}$d7qwHLpcTBa=8`)^$L!G%-"
    "!*a|{5<SwWF+ZL+L8LCA}K_&pl)46c?%xA)|z7VM5H+_WgRs88OJe~zSGmAZcY6eEccXlQ2RyOpsmyveX<Ue-"
    "nwMPCpkzSl9i-JY%vj?L0((;t&7%SYm2o6F%GdhqISQ9`Np-PS?A4VW?M6_F+wklNZ)EVv?JOUZJGA7HU$niMC%8i|J3=jwr"
    "RrTzp+YMWpI|Vidy-"
    "R#dKB@D~83bcji6ww7J7vXbv}9n#IhZ`9Lp*oSxG*YV)))h_EwUw~_X}R!ys*mHn6X+Z@IW<GAtEh;9<oG^3c0jdS7OJ<&^l"
    "q%F|~YR$Ep+P7K(7<~pUjh0MHsKwP{{eNWh%RfIh|M~cQd_F!O|6d<dtP^B6tqE@xJOlrRm*o|3mg6PyaW0;YC*&TF#_z-TH"
    "nQpLM_58WmV|jM8hb!b!{8Uw@w69hM9a`@G&X%tF2HQZkY*%5@yTgxfR)&+VnjD~>yz}Jdfo8jUdcgLN{_C;)b4*G`*u0)z_"
    "zf<>>kc*>=fJ0R<Oye4{OMZv6ReV@98~yhVFzbOr`^9Yg&yKq^YP&pORx_IT=bCf-"
    "r4z6453ys~WnoU!S4(*PH1T^>4zDX2#Who&I0H$@#B4+S2@ND7<zZTg#TR8EiP~!s;Q`H1OM}^fD}d6P-"
    "`T(jRGaTA3Dr#|P*ea*k{ylSoHWj-"
    "(>*tnF3@D`b{7Uc=<a>D~2udTBk6o;Lh0L{itl&Yx11m!gW5W{p`Z)|Ax>zng9XIPNWafUZZRe>3^ov?R?=6H!T@le36*D(O"
    "zDlk9MYtJZv&P;_{~ZGE{uP;aSMg2!h-"
    "tTDo|zSbUpa^y(qHX4;hurHX4UcF0?(3Nx&9Ynj(CbSAIO0&|$sNlEcI@ymJ9)rAAB{@k1d1P(12EiEa7%AX<Q{eKo;6fQ;x"
    "Z&rV>(8}&+O<!Tljo3Xm_>`|LOPWWMwiy0rD;Bz5l-"
    "*ZX!IfKcPET~Jn0GBEk@F!WA9lztg%)dD~`3tP{umFFJdi<yvEgSJsRfIJ?)Bi1_t=4&hD?tZ4#fR4?n-"
    "&f!Du;;h!b@FoEZhaikAviJTThw|eA-"
    "b<$d44Ylf88Lda=bmOi*UT=UJPK$0ekkeb*MeUfjSKFqo|D+vgrB#g#C)3F^GJ%XF14uX0iqs|L$u}f(_`Zv`)>Uh-wb&YAw"
    "X#ZE$*foADzl}rMQ^3&*AwUhIlZo((00S=S80o2^;7=^jPL2M&pbV2ma~4eCRuZ>g_uV(t?}s7j#mBfeHU@853u?LW-"
    "~LJF&ME%AkwSaf$%dCKE9%0gf>X)t#$jC_1masQ*)BJ!rWl4GnbfC&4Kv5h#4^N>&0|Szo2c_7HSg^V|T5s)=X=l)zYeJ75;"
    "5({<NOdNNc<YKP*N}^}}&}rDfI9YpJy4T4F7M7Wd!obp@Y~&&TKE^YQuke0)AWAOF7|{j92FGx?H^g3q6zXW;SM>0&w-"
    "9$$}^r-"
    "f)Xnv6zJgFYb_$zHO8Od`F>52PeX2OD}|?Sv)Nv*KBM4I6&jN3RK&Pp8Myx&B^zqTSTa!}|7p^5mGDY$tcgbMgwehrhmS^k%"
    "Y{OeFo`f0fDCBnctprnS`?4V#Z=?K50slRj8)sF%@m=_&M>x(Yu!|3tg{iQaede;$j?zx{K#6+sG<TBI>)N*a;cVb9G#Vu#-"
    "ydyh5S>S~p+gtg9yZY<Ti>(!9k40`<VGZEfvPs6cZ_?NSSgfQE4)@#col<4HOb;mksZMJ4uy{u~1m)1jby754ttT)q3{Q4dN"
    "M)=;hTiPY<w087g*ny^-@vU-J1FH#)zM_@SN^HG1x0+pz1A0&WJ3SNfs`L-qBkekJdO|y>?bf#a8yH^(bAq|W+>1!(nw`u-"
    "#$>&so>q7DDEfn6?~&TBZO~R}OSJ|6W`5iL|9Ui_dpN?6uNLW~b^L7epO4SS=i~G7`S^T%K0Y6xkI%>F<MZ)vd;BlN{|Ey"
)


@dataclass
class RecordProgressionEntry:
    """One milestone in the unconditional classical-BV H_2 progression."""

    stage: str
    k: int
    diameter: int
    trial_family: str
    quotient_lower: float
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_h2_bv_30582_witness(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
) -> ThreeFeatureWitness:
    """Materialize the exact grid-aligned k = 3,404 (M = 22, P = 253, N_R = 119) 3-feature witness."""
    return load_embedded_3feat_witness(
        H2_BV_30582_K3404_DEEP_SPEC,
        _HEIGHTS_K3404_M22_B85,
        inv_h=inv_h,
        modes=modes,
    )


def build_h2_bv_30582_witness_from_scratch(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
) -> tuple[float, ThreeFeatureWitness]:
    """Recompute the k = 3,404 (M = 22, P = 253, N_R = 119) witness from scratch via matrix-free eigsh."""
    return build_3feat_witness_from_scratch(
        H2_BV_30582_K3404_DEEP_SPEC,
        inv_h=inv_h,
        modes=modes,
    )


def certify_h2_bv_30582(
    *,
    inv_h: int | None = None,
    modes: int | None = None,
    dps: int | None = None,
    tuple_path: str | Path = DEFAULT_BV_3409_TUPLE_PATH,
) -> Phase15H2RecordResult:
    """Live 100% outward-rounded `mpmath.iv` certification of Classical-BV H_2 <= 30,582 (k = 3,404)."""
    return _certify_record_spec(
        H2_BV_30582_K3404_DEEP_SPEC,
        _HEIGHTS_K3404_M22_B85,
        inv_h=inv_h,
        modes=modes,
        dps=dps,
        tuple_path=tuple_path,
    )


def get_phase16_deep_3feat_progression() -> list[RecordProgressionEntry]:
    """Return the complete unconditional classical-BV H_2 record progression through Phase 16."""
    return [
        RecordProgressionEntry(
            stage="Baseline (classical-bv-30634)",
            k=3409,
            diameter=30634,
            trial_family="2D (max, sum)",
            quotient_lower=8.000181,
            certified=True,
        ),
        RecordProgressionEntry(
            stage="Phase 13 KAIOKEN",
            k=3408,
            diameter=30628,
            trial_family="2D (max, sum)",
            quotient_lower=8.000008746431282,
            certified=True,
        ),
        RecordProgressionEntry(
            stage="Phase 15 Track A1 (k=3,407)",
            k=3407,
            diameter=30612,
            trial_family="3-Feature (M_1, M_2, S), M=16",
            quotient_lower=8.000216858697188,
            certified=True,
        ),
        RecordProgressionEntry(
            stage="Phase 15 Track A1 (k=3,406)",
            k=3406,
            diameter=30606,
            trial_family="3-Feature (M_1, M_2, S), M=18",
            quotient_lower=8.000227337068820,
            certified=True,
        ),
        RecordProgressionEntry(
            stage="Phase 16 Track 1 (k=3,404, deep M=22)",
            k=3404,
            diameter=30582,
            trial_family="3-Feature (M_1, M_2, S), M=22",
            quotient_lower=8.000099602872300,
            certified=True,
        ),
        RecordProgressionEntry(
            stage="Phase 16 Continuum Floor Probe (k=3,403, M=24)",
            k=3403,
            diameter=30574,
            trial_family="3-Feature (M_1, M_2, S), M=24",
            quotient_lower=7.999925613293828,
            certified=False,
        ),
    ]


__all__ = [
    "H2_BV_30582_K3404_DEEP_SPEC",
    "H2_BV_30574_K3403_FLOOR_PROBE",
    "RecordProgressionEntry",
    "Phase15H2RecordResult",
    "ThreeFeatureCertResult",
    "ThreeFeatureWitness",
    "load_h2_bv_30582_witness",
    "build_h2_bv_30582_witness_from_scratch",
    "certify_h2_bv_30582",
    "certify_3feat_enlarged_simplex",
    "get_phase16_deep_3feat_progression",
]
